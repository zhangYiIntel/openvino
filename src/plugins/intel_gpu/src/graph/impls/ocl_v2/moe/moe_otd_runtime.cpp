// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>

#include "intel_gpu/runtime/debug_configuration.hpp"
#ifdef __linux__
#    include <fcntl.h>
#    include <unistd.h>
#    include <cerrno>
#endif
#include "openvino/core/parallel.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

namespace {
std::atomic<uint64_t> g_direct_ok{0}, g_direct_bounce{0}, g_direct_fail{0};
std::atomic<uint64_t> g_exec_count{0};

std::FILE* get_trace_file() {
    static std::FILE* file = [] {
        const char* path = std::getenv("MOE_OTD_TRACE_FILE");
        return path && *path ? std::fopen(path, "w") : nullptr;
    }();
    return file;
}
std::mutex g_trace_mutex;
}  // namespace

bool expert_trace_enabled() {
    return get_trace_file() != nullptr;
}

void trace_expert_lookup(const void* provider, bool simultaneous, const std::vector<std::pair<uint32_t, bool>>& experts_and_miss) {
    std::FILE* file = get_trace_file();
    if (!file) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    std::fprintf(file, "%llu %llx %c", static_cast<unsigned long long>(g_exec_count.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(provider)), simultaneous ? 'S' : 'A');
    for (const auto& [expert, miss] : experts_and_miss) {
        std::fprintf(file, " %u:%d", expert, miss ? 1 : 0);
    }
    std::fputc('\n', file);
}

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
    std::fprintf(stderr, "[OTD_READ] direct_ok=%llu direct_bounce=%llu direct_fail=%llu\n", static_cast<unsigned long long>(g_direct_ok.load()),
                 static_cast<unsigned long long>(g_direct_bounce.load()), static_cast<unsigned long long>(g_direct_fail.load()));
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
    struct CountExecution {
        ~CountExecution() {
            g_exec_count.fetch_add(1, std::memory_order_relaxed);
            if (auto* file = get_trace_file()) {
                std::lock_guard<std::mutex> lock(g_trace_mutex);
                std::fflush(file);
            }
        }
    } count_execution;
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
        uint64_t hits = 0, misses = 0, loads = 0, disk_ns = 0, copy_ns = 0, grouped_fb = 0, batched_fb = 0, load_wall_ns = 0, load_bytes = 0;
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
    cur.load_wall_ns = perf->load_wall_ns.load(std::memory_order_relaxed);
    cur.load_bytes = perf->load_bytes.load(std::memory_order_relaxed);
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
                     "load_wall_ms=%.1f load_mb=%.1f grouped_fb=%llu batched_fb=%llu since_prev_infer_ms=%.1f\n",
                     static_cast<unsigned long long>(infer_idx),
                     static_cast<unsigned long long>(lookups),
                     static_cast<unsigned long long>(h),
                     static_cast<unsigned long long>(m),
                     100.0 * static_cast<double>(h) / static_cast<double>(lookups),
                     static_cast<unsigned long long>(cur.loads - prev.loads),
                     static_cast<double>(cur.disk_ns - prev.disk_ns) / 1e6,
                     static_cast<double>(cur.copy_ns - prev.copy_ns) / 1e6,
                     static_cast<double>(cur.load_wall_ns - prev.load_wall_ns) / 1e6,
                     static_cast<double>(cur.load_bytes - prev.load_bytes) / 1048576.0,
                     static_cast<unsigned long long>(cur.grouped_fb - prev.grouped_fb),
                     static_cast<unsigned long long>(cur.batched_fb - prev.batched_fb),
                     wall_ms);
        ++infer_idx;
    }
    prev = cur;
    prev_time = now;
}

namespace {
int get_read_mode() {
    static const int mode = [] {
        const char* v = std::getenv("MOE_OTD_READ_MODE");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}
}  // namespace

int ParallelWeightReader::open_direct() {
#ifdef __linux__
    std::lock_guard<std::mutex> lock(_direct_mutex);
    if (!_direct_tried) {
        _direct_tried = true;
        _direct_fd = ::open(_weights_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (_direct_fd < 0) {
            std::fprintf(stderr, "[OTD_READ] O_DIRECT open failed: errno=%d (%s)\n", errno, std::strerror(errno));
        }
    }
#endif
    return _direct_fd;
}

void ParallelWeightReader::read(char* dst, size_t size, size_t file_offset) {
    ensure_open();
#ifdef __linux__
    const int mode = _force_direct ? 2 : get_read_mode();
    if (mode == 2) {
        const int fd = open_direct();
        if (fd >= 0) {
            constexpr size_t A = 4096;
            auto pread_at_least = [&](char* buf, size_t need, size_t capacity, size_t off) {
                size_t done = 0;
                while (done < need) {
                    const ssize_t n = ::pread(fd, buf + done, capacity - done, static_cast<off_t>(off + done));
                    if (n <= 0) {
                        return false;
                    }
                    done += static_cast<size_t>(n);
                }
                return true;
            };
            if (reinterpret_cast<uintptr_t>(dst) % A == 0 && file_offset % A == 0 && size % A == 0) {
                if (pread_at_least(dst, size, size, file_offset)) {
                    g_direct_ok.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            } else {
                const size_t a0 = file_offset & ~(A - 1);
                const size_t a1 = (file_offset + size + A - 1) & ~(A - 1);
                void* bounce = nullptr;
                if (posix_memalign(&bounce, A, a1 - a0) == 0) {
                    const bool ok = pread_at_least(static_cast<char*>(bounce), file_offset + size - a0, a1 - a0, a0);
                    if (ok) {
                        std::memcpy(dst, static_cast<char*>(bounce) + (file_offset - a0), size);
                    }
                    std::free(bounce);
                    if (ok) {
                        g_direct_bounce.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            if (g_direct_fail.fetch_add(1, std::memory_order_relaxed) == 0) {
                std::fprintf(stderr, "[OTD_READ] O_DIRECT read failed (errno=%d %s), falling back to buffered; dst%%4096=%zu off%%4096=%zu size%%4096=%zu\n",
                             errno,
                             std::strerror(errno),
                             static_cast<size_t>(reinterpret_cast<uintptr_t>(dst) % A),
                             file_offset % A,
                             size % A);
            }
        }
    }
#endif
#ifdef _WIN32
    ov::FileHandle handle = ov::util::open_file_for_read(_weights_path);
    const bool ok = ov::util::positional_read(handle, dst, size, file_offset);
    ov::util::close_file_handle(handle);
#else
    const bool ok = ov::util::positional_read(_shared_handle, dst, size, file_offset);
#endif
    if (!ok) {
        OPENVINO_THROW("Failed to read enough bytes from OTD weight file");
    }
}

void transpose_slice(std::vector<uint8_t>& payload, const SlicedTensor& tensor) {
    if (tensor.transpose_rows == 0) {
        return;
    }
    const size_t rows = tensor.transpose_rows;
    const size_t cols = tensor.transpose_cols;
    const size_t es = tensor.element_size;
    OPENVINO_ASSERT(rows * cols * es == payload.size(), "OTD: a slice of ", payload.size(), " bytes is not a ", rows, "x", cols, " matrix of ", es, "-byte elements");
    std::vector<uint8_t> out(payload.size());
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            std::memcpy(out.data() + (c * rows + r) * es, payload.data() + (r * cols + c) * es, es);
        }
    }
    payload.swap(out);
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
        transpose_slice(payload, tensor);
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
        char* direct_dst = nullptr;  // EXPERIMENT MOE_OTD_READ_INTO_SLOT: the slot itself, when it is host-accessible
        uint64_t io_ns = 0;
    };
    static const bool into_slot = [] {
        const char* v = std::getenv("MOE_OTD_READ_INTO_SLOT");
        return v && std::atoi(v) != 0;
    }();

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
                char* direct_dst = nullptr;
                if (into_slot && tensor.transpose_rows == 0) {
                    const auto type = tensor.slots->get_allocation_type();
                    if ((type == cldnn::allocation_type::usm_host || type == cldnn::allocation_type::usm_shared) && tensor.slots->buffer_ptr()) {
                        direct_dst = static_cast<char*>(tensor.slots->buffer_ptr()) + index_and_slot[j].second * tensor.slice_size;
                    }
                }
                static std::once_flag diag_once;
                if (into_slot)
                std::call_once(diag_once, [&] {
                    std::fprintf(stderr, "[OTD_READ] slot_alloc_type=%d (usm_host=%d usm_shared=%d usm_device=%d) into_slot=%d direct_dst=%s file_offset%%4096=%zu\n",
                                 static_cast<int>(tensor.slots->get_allocation_type()), static_cast<int>(cldnn::allocation_type::usm_host),
                                 static_cast<int>(cldnn::allocation_type::usm_shared), static_cast<int>(cldnn::allocation_type::usm_device), into_slot ? 1 : 0,
                                 direct_dst ? "yes" : "no", static_cast<size_t>(tensor.file_offset % 4096));
                });
                tasks.push_back({&tensor, src_offset, direct_dst ? std::vector<uint8_t>() : std::vector<uint8_t>(tensor.slice_size), direct_dst, 0});
            }
        }

        std::exception_ptr first_error;
        std::mutex error_mutex;
        auto read_one = [&](size_t i) {
            auto& task = tasks[i];
            try {
                const auto t0 = std::chrono::steady_clock::now();
                weight_reader.read(task.direct_dst ? task.direct_dst : reinterpret_cast<char*>(task.payload.data()), task.tensor->slice_size, task.src_offset);
                transpose_slice(task.payload, *task.tensor);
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
                if (!task.direct_dst) {
                    tensor.slots->copy_from(exec_stream, task.payload.data(), 0, slot * tensor.slice_size, tensor.slice_size, true);
                }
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
