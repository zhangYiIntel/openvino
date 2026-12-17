// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "lru_cache.hpp"
#include "openvino/util/parallel_io.hpp"

namespace cl {
class CommandQueue;
class Event;
}  // namespace cl

namespace ov::intel_gpu::ocl::moe_otd {

cl::CommandQueue create_copy_queue(cldnn::stream& compute_stream);
std::vector<cl::Event> copy_dependencies(cldnn::stream& producer, const std::vector<cldnn::event::ptr>& events);

// Lightweight perf counters for OTD profiling.
// Enabled by setting MOE_OTD_PERF_LOG=1 environment variable.
// Counters are printed to stderr on process exit.
struct OtdPerfCounters {
    std::atomic<uint64_t> gpu_hits{0};
    std::atomic<uint64_t> gpu_misses{0};
    std::atomic<uint64_t> disk_io_ns{0};
    std::atomic<uint64_t> gpu_copy_ns{0};
    std::atomic<uint64_t> load_wall_ns{0};  // wall time of the expert loads of the calling thread (all the reads of a layer overlap)
    std::atomic<uint64_t> load_bytes{0};
    std::atomic<uint64_t> tensor_load_count{0};
    std::atomic<uint64_t> batched_fallbacks{0};
    std::atomic<uint64_t> grouped_fallbacks{0};
    std::atomic<uint64_t> created_onednn_kernels{0};
    std::atomic<uint64_t> les_upload_chunks{0};
    std::atomic<uint64_t> les_upload_bytes{0};
    std::atomic<uint64_t> les_upload_read_ns{0};
    std::atomic<uint64_t> les_waves{0};
    std::atomic<uint64_t> les_ready_pairs{0};
    std::atomic<uint64_t> les_missing_pairs{0};
    std::atomic<uint64_t> les_shared_pairs{0};
    std::atomic<uint64_t> les_prediction_matches{0};
    std::atomic<uint64_t> les_prediction_pairs{0};
    std::atomic<uint64_t> les_proxy_weight_initializations{0};
    std::atomic<uint64_t> les_proxy_fc_ns{0};
    std::atomic<uint64_t> les_proxy_topk_ns{0};
    std::atomic<uint64_t> les_proxy_submit_ns{0};
    // Breakdown of the decode path of a layer (MOE_OTD_PERF_LOG>=2), all wall time of the calling thread:
    std::atomic<uint64_t> sync_ns{0};         // stream.finish() + D2H of the topk ids before the lookup (= the GPU work of the previous layer being waited for)
    std::atomic<uint64_t> acquire_ns{0};      // whole try_acquire_simultaneous (lookup + loads)
    std::atomic<uint64_t> prep_ns{0};         // building the read tasks / buffers of a load batch
    std::atomic<uint64_t> read_wall_ns{0};    // the parallel reads of a load batch (wall time of the parallel_for)
    std::atomic<uint64_t> src_copy_ns{0};     // device copies of the resident sources (scales / zero points), enqueue time
    std::atomic<uint64_t> post_ns{0};         // expert index upload + pointer setup after the lookup
    std::atomic<uint64_t> bounce_copy_ns{0};  // thread time of the memcpy from the bounce block into the slots (packed into-slot path)
    std::atomic<uint64_t> acquire_calls{0};
    std::atomic<uint64_t> load_calls{0};  // load batches with at least one miss
    // Latency of one expert-piece read (the pread of a file slice / the preadv of a packed block) in log2(us) buckets: bucket i = [2^i, 2^(i+1)) us
    static constexpr size_t kLatBuckets = 16;
    std::atomic<uint64_t> read_lat_hist[kLatBuckets] = {};
    void add_read_latency_ns(uint64_t ns) {
        uint64_t us = ns / 1000;
        size_t b = 0;
        while (us > 1 && b + 1 < kLatBuckets) {
            us >>= 1;
            ++b;
        }
        read_lat_hist[b].fetch_add(1, std::memory_order_relaxed);
    }

    void dump() const;
};

OtdPerfCounters* get_perf_counters();
bool les_trace_enabled();
/// Number of network executions finished so far (the `exec` column of MOE_OTD_TRACE_FILE).
uint64_t exec_count();
bool les_prediction_compare_enabled();
uint64_t les_device_time(cldnn::stream& stream);
void les_trace_interval(const char* kind, uint64_t start, uint64_t end);

// With MOE_OTD_PERF_LOG=2, prints the counters accumulated since the previous call (one line per infer that did expert lookups).
// Called once at the end of every network execution; a no-op unless the level is >= 2.
void perf_log_infer_end();

/// With MOE_OTD_TRACE_FILE=<path>, appends one line per expert lookup call: `<exec> <provider> <S|A> <expert>:<miss> ...` where `exec` is the
/// number of network executions finished so far, `S` is a simultaneous acquisition (experts de-duplicated, in first-seen order) and `A` a single one.
/// For offline analysis of the expert access pattern; a no-op when the variable is not set.
void trace_expert_lookup(const void* provider, bool simultaneous, const std::vector<std::pair<uint32_t, bool>>& experts_and_miss);
bool expert_trace_enabled();

/// Frees the recycled host buffers of MOE_OTD_PERSISTENT_BUFS
void release_payload_pool();

class ParallelWeightReader {
public:
    /// `force_direct`: read with O_DIRECT whatever MOE_OTD_READ_MODE says (Linux; a failing direct read falls back to a buffered one)
    explicit ParallelWeightReader(const std::filesystem::path& weights_path, bool force_direct = false) : _weights_path(weights_path), _force_direct(force_direct) {}

    ~ParallelWeightReader() {
        release_payload_pool();
        if (_opened) {
            ov::util::close_file_handle(_shared_handle);
        }
    }

    ParallelWeightReader(const ParallelWeightReader&) = delete;
    ParallelWeightReader& operator=(const ParallelWeightReader&) = delete;

    const std::filesystem::path& path() const {
        return _weights_path;
    }

    size_t file_size() {
        ensure_open();
        return _file_size;
    }

    /// Thread-safe: may be called concurrently (positional reads; on Windows every call uses its own handle).
    /// MOE_OTD_READ_MODE=2 reads with O_DIRECT (Linux, off by default; unaligned slices go through an aligned bounce buffer, failures fall back to buffered).
    void read(char* dst, size_t size, size_t file_offset);
    /// O_DIRECT read of the 4096-aligned window around [file_offset, file_offset + size) into `aligned_buf` (4096-aligned, capacity >= size + 8192).
    /// On success the requested bytes are at aligned_buf + skew. false (nothing usable read) when O_DIRECT is not active or fails: use read() then.
    bool read_window(char* aligned_buf, size_t capacity, size_t file_offset, size_t size, size_t& skew);

    struct Segment {
        char* dst;
        size_t size;
    };
    /// Reads the consecutive file range [file_offset, file_offset + sum of the sizes) into the segments in order, with one vectored read.
    /// With O_DIRECT (Linux; the offset, destinations and sizes must be multiples of 512, otherwise or on a failure it is read buffered)
    /// the data goes from the device straight to the destinations. Thread-safe like read().
    void read_scatter(const Segment* segments, size_t count, size_t file_offset);
    /// Only the O_DIRECT vectored read of read_scatter: false (nothing is read, errno is set) when it does not apply or fails, e.g. with EFAULT
    /// when a destination cannot be pinned for DMA (the driver-mapped usm_host memory of this iGPU is such memory).
    bool try_read_scatter_direct(const Segment* segments, size_t count, size_t file_offset);

private:
    void ensure_open() {
        std::call_once(_open_once, [this] {
            std::streamoff file_size = 0;
            ov::util::get_file_handle_and_size(_weights_path, 0, _shared_handle, file_size);
            _file_size = static_cast<size_t>(file_size);
            _opened = true;
        });
    }

    std::filesystem::path _weights_path;
    std::once_flag _open_once;
    ov::FileHandle _shared_handle{};
    int _direct_fd = -1;
    bool _direct_tried = false;
    bool _force_direct = false;
    std::mutex _direct_mutex;
    int open_direct();
    size_t _file_size = 0;
    bool _opened = false;
};

// A constant sliced along its outer dimension (e.g. one slice per expert) whose slices are loaded on demand into a slot buffer
struct SlicedTensor {
    cldnn::memory::ptr slots;   // slice `i` of the buffer holds the slice loaded into slot `i`
    size_t slice_size = 0;      // bytes
    cldnn::memory::ptr source;  // device-resident tensor with every slice; null: the slices are read from the weights file
    size_t file_offset = 0;     // of slice 0 in the weights file, used without `source`
    // A slice read from the file is a row-major [rows, cols] matrix of `element_size`-byte elements that the slot stores transposed ([cols, rows]):
    // the file holds the layout of the IR, the graph consumes the scales in the byfx layout. 0: stored as is.
    size_t transpose_rows = 0;
    size_t transpose_cols = 0;
    size_t element_size = 0;
};

/// Transposes a slice read from the file in place when the tensor is marked for it (see SlicedTensor::transpose_rows); otherwise a no-op.
void transpose_slice(std::vector<uint8_t>& payload, const SlicedTensor& tensor);

/// Loads slice `index` of each tensor into slot `slot` of its slot buffer.
/// Slices are read from the weights file as stored, or copied on the device from `source`. The file reads are complete on return;
/// the device copies are not waited for on an in-order queue, where the kernels that read the slots are enqueued after them.
void fill_weights_memory(cldnn::stream& exec_stream, ParallelWeightReader& weight_reader, const std::vector<SlicedTensor>& tensors, size_t index, size_t slot);

struct LookaheadStagingPool {
    struct Chunk {
        cldnn::memory::ptr memory;
        cldnn::event::ptr upload;
    };
    static constexpr size_t chunk_bytes = 8 * 1024 * 1024;
    std::array<Chunk, 2> chunks;
    size_t cursor = 0;
};

std::vector<cldnn::event::ptr> fill_weights_memory_async(cldnn::stream& transfer_stream,
                                                         ParallelWeightReader& weight_reader,
                                                         const std::vector<SlicedTensor>& tensors,
                                                         const std::vector<uint32_t>& experts,
                                                         const std::vector<size_t>& slots,
                                                         uint64_t* uploaded_bytes = nullptr,
                                                         LookaheadStagingPool* staging_pool = nullptr,
                                                         bool defer_completion = false,
                                                         const cl::CommandQueue* copy_queue = nullptr);

/// Same as fill_weights_memory for several (slice index, slot) pairs at once. All the file reads of the batch are issued concurrently
/// (the weights file is read with positional reads, so they are independent), then the device copies are enqueued in order on the calling thread.
/// The result is identical to calling fill_weights_memory for each pair in sequence.
void fill_weights_memory_batch(cldnn::stream& exec_stream,
                               ParallelWeightReader& weight_reader,
                               const std::vector<SlicedTensor>& tensors,
                               const std::vector<std::pair<size_t, size_t>>& index_and_slot);

}  // namespace ov::intel_gpu::ocl::moe_otd