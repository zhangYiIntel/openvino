// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/parallel.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

void OtdPerfCounters::dump() const {
    const auto hits = gpu_hits.load(std::memory_order_relaxed);
    const auto misses = gpu_misses.load(std::memory_order_relaxed);
    const auto total = hits + misses;
    const auto loads = tensor_load_count.load(std::memory_order_relaxed);
    GPU_DEBUG_INFO << "[OTD_PERF] gpu_hits=" << hits << ", gpu_misses=" << misses << ", gpu_hit_rate=" << (total > 0 ? 100.0 * hits / total : 0.0) << "%"
                   << ", tensor_loads=" << loads << ", avg_disk_io_us=" << (loads > 0 ? disk_io_ns.load(std::memory_order_relaxed) / 1000 / loads : 0)
                   << ", avg_gpu_copy_us=" << (loads > 0 ? gpu_copy_ns.load(std::memory_order_relaxed) / 1000 / loads : 0)
                   << ", total_disk_io_ms=" << disk_io_ns.load(std::memory_order_relaxed) / 1000000
                   << ", total_gpu_copy_ms=" << gpu_copy_ns.load(std::memory_order_relaxed) / 1000000
                   << ", batched_fallbacks=" << batched_fallbacks.load(std::memory_order_relaxed)
                   << ", grouped_fallbacks=" << grouped_fallbacks.load(std::memory_order_relaxed)
                   << ", created_onednn_kernels=" << created_onednn_kernels.load(std::memory_order_relaxed) << std::endl;
}

OtdPerfCounters* get_perf_counters() {
    static bool enabled = std::getenv("MOE_OTD_PERF_LOG") != nullptr;
    if (!enabled) {
        return nullptr;
    }

    static OtdPerfCounters counters;
    static bool registered = [] {
        std::atexit([] {
            counters.dump();
        });
        return true;
    }();
    (void)registered;
    return &counters;
}

void perf_log_infer_end() {
    static const int level = [] {
        const char* v = std::getenv("MOE_OTD_PERF_LOG");
        return v ? std::atoi(v) : 0;
    }();
    if (level < 2) {
        return;
    }
    auto* perf = get_perf_counters();
    if (!perf) {
        return;
    }
    struct Snapshot {
        uint64_t hits = 0, misses = 0, loads = 0, disk_ns = 0, copy_ns = 0, grouped_fb = 0, batched_fb = 0;
    };
    static Snapshot prev;
    static uint64_t infer_idx = 0;
    static auto prev_time = std::chrono::steady_clock::now();
    Snapshot cur;
    cur.hits = perf->gpu_hits.load(std::memory_order_relaxed);
    cur.misses = perf->gpu_misses.load(std::memory_order_relaxed);
    cur.loads = perf->tensor_load_count.load(std::memory_order_relaxed);
    cur.disk_ns = perf->disk_io_ns.load(std::memory_order_relaxed);
    cur.copy_ns = perf->gpu_copy_ns.load(std::memory_order_relaxed);
    cur.grouped_fb = perf->grouped_fallbacks.load(std::memory_order_relaxed);
    cur.batched_fb = perf->batched_fallbacks.load(std::memory_order_relaxed);
    const uint64_t lookups = (cur.hits - prev.hits) + (cur.misses - prev.misses);
    const auto now = std::chrono::steady_clock::now();
    if (lookups != 0) {
        const uint64_t h = cur.hits - prev.hits;
        const uint64_t m = cur.misses - prev.misses;
        const double wall_ms = std::chrono::duration<double, std::milli>(now - prev_time).count();
        std::fprintf(stderr,
                     "[OTD_INFER] idx=%llu lookups=%llu hits=%llu misses=%llu hit_rate=%.1f%% tensor_loads=%llu disk_io_ms=%.1f gpu_copy_ms=%.1f "
                     "grouped_fb=%llu batched_fb=%llu since_prev_infer_ms=%.1f\n",
                     static_cast<unsigned long long>(infer_idx),
                     static_cast<unsigned long long>(lookups),
                     static_cast<unsigned long long>(h),
                     static_cast<unsigned long long>(m),
                     100.0 * static_cast<double>(h) / static_cast<double>(lookups),
                     static_cast<unsigned long long>(cur.loads - prev.loads),
                     static_cast<double>(cur.disk_ns - prev.disk_ns) / 1e6,
                     static_cast<double>(cur.copy_ns - prev.copy_ns) / 1e6,
                     static_cast<unsigned long long>(cur.grouped_fb - prev.grouped_fb),
                     static_cast<unsigned long long>(cur.batched_fb - prev.batched_fb),
                     wall_ms);
        ++infer_idx;
    }
    prev = cur;
    prev_time = now;
}

void fill_weights_memory(cldnn::stream& exec_stream, ParallelWeightReader& weight_reader, const std::vector<SlicedTensor>& tensors, size_t index, size_t slot) {
    auto* perf = get_perf_counters();
    // Sources and slots outlive the device copies
    const bool blocking = exec_stream.get_queue_type() != cldnn::QueueTypes::in_order;
    std::vector<uint8_t> payload;

    for (const auto& tensor : tensors) {
        if (tensor.source) {
            tensor.slots->copy_from(exec_stream, *tensor.source, index * tensor.slice_size, slot * tensor.slice_size, tensor.slice_size, blocking);
            continue;
        }
        const size_t weight_file_size = weight_reader.file_size();
        const size_t src_offset = tensor.file_offset + (index * tensor.slice_size);
        OPENVINO_ASSERT(src_offset <= weight_file_size && tensor.slice_size <= weight_file_size - src_offset,
                        "Read range out of file: src_offset=",
                        src_offset,
                        ", slice_size=",
                        tensor.slice_size,
                        ", file_size=",
                        weight_file_size,
                        ", index=",
                        index);
        payload.resize(tensor.slice_size);
        const auto t0 = std::chrono::steady_clock::now();
        weight_reader.read(reinterpret_cast<char*>(payload.data()), tensor.slice_size, src_offset);
        const auto t1 = std::chrono::steady_clock::now();
        tensor.slots->copy_from(exec_stream, payload.data(), 0, slot * tensor.slice_size, tensor.slice_size, true);
        if (perf) {
            const auto t2 = std::chrono::steady_clock::now();
            perf->disk_io_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()), std::memory_order_relaxed);
            perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
                                        std::memory_order_relaxed);
            perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}


void fill_weights_memory_batch(cldnn::stream& exec_stream,
                               ParallelWeightReader& weight_reader,
                               const std::vector<SlicedTensor>& tensors,
                               const std::vector<std::pair<size_t, size_t>>& index_and_slot) {
    auto* perf = get_perf_counters();
    const bool blocking = exec_stream.get_queue_type() != cldnn::QueueTypes::in_order;
    // Bounds the temporary host buffers: one batch holds at most kMaxJobsPerBatch experts' file slices
    constexpr size_t kMaxJobsPerBatch = 16;

    struct ReadTask {
        const SlicedTensor* tensor;
        size_t src_offset;
        std::vector<uint8_t> payload;
        uint64_t io_ns = 0;
    };

    for (size_t begin = 0; begin < index_and_slot.size(); begin += kMaxJobsPerBatch) {
        const size_t end = std::min(index_and_slot.size(), begin + kMaxJobsPerBatch);

        // Tasks are job-major, in the order of `tensors`, and only for the tensors read from the file
        std::vector<ReadTask> tasks;
        for (size_t j = begin; j < end; j++) {
            const size_t index = index_and_slot[j].first;
            for (const auto& tensor : tensors) {
                if (tensor.source) {
                    continue;
                }
                const size_t weight_file_size = weight_reader.file_size();
                const size_t src_offset = tensor.file_offset + (index * tensor.slice_size);
                OPENVINO_ASSERT(src_offset <= weight_file_size && tensor.slice_size <= weight_file_size - src_offset,
                                "Read range out of file: src_offset=",
                                src_offset,
                                ", slice_size=",
                                tensor.slice_size,
                                ", file_size=",
                                weight_file_size,
                                ", index=",
                                index);
                tasks.push_back({&tensor, src_offset, std::vector<uint8_t>(tensor.slice_size), 0});
            }
        }

        std::exception_ptr first_error;
        std::mutex error_mutex;
        auto read_one = [&](size_t i) {
            auto& task = tasks[i];
            try {
                const auto t0 = std::chrono::steady_clock::now();
                weight_reader.read(reinterpret_cast<char*>(task.payload.data()), task.tensor->slice_size, task.src_offset);
                task.io_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!first_error) {
                    first_error = std::current_exception();
                }
            }
        };
        if (tasks.size() > 1) {
            ov::parallel_for(tasks.size(), read_one);
        } else if (tasks.size() == 1) {
            read_one(0);
        }
        if (first_error) {
            std::rethrow_exception(first_error);
        }

        // Device copies, in the same order as the sequential path
        size_t next_task = 0;
        for (size_t j = begin; j < end; j++) {
            const size_t index = index_and_slot[j].first;
            const size_t slot = index_and_slot[j].second;
            for (const auto& tensor : tensors) {
                if (tensor.source) {
                    tensor.slots->copy_from(exec_stream, *tensor.source, index * tensor.slice_size, slot * tensor.slice_size, tensor.slice_size, blocking);
                    continue;
                }
                auto& task = tasks[next_task++];
                const auto t1 = std::chrono::steady_clock::now();
                tensor.slots->copy_from(exec_stream, task.payload.data(), 0, slot * tensor.slice_size, tensor.slice_size, true);
                if (perf) {
                    const auto t2 = std::chrono::steady_clock::now();
                    perf->disk_io_ns.fetch_add(task.io_ns, std::memory_order_relaxed);
                    perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()),
                                                std::memory_order_relaxed);
                    perf->tensor_load_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
}

}  // namespace ov::intel_gpu::ocl::moe_otd
