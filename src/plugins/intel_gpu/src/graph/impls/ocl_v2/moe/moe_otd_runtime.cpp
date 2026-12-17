// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "intel_gpu/runtime/debug_configuration.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_event.hpp"
#    include "runtime/ocl/ocl_memory.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif
#ifdef __linux__
#    include <fcntl.h>
#    include <sys/uio.h>
#    include <unistd.h>
#    include <cerrno>
#endif
#include "openvino/core/parallel.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

#ifdef OV_GPU_WITH_OCL_RT
cl::CommandQueue create_copy_queue(cldnn::stream& compute_stream) {
    const auto& queue = dynamic_cast<cldnn::ocl::ocl_stream&>(compute_stream).get_cl_queue();
    const auto properties = queue.getInfo<CL_QUEUE_PROPERTIES>() & CL_QUEUE_PROFILING_ENABLE;
    return cl::CommandQueue(queue.getInfo<CL_QUEUE_CONTEXT>(), queue.getInfo<CL_QUEUE_DEVICE>(), properties);
}

std::vector<cl::Event> copy_dependencies(cldnn::stream& producer, const std::vector<cldnn::event::ptr>& events) {
    std::vector<cl::Event> dependencies;
    bool needs_marker = events.empty();
    const auto collect = [&](const auto& self, const cldnn::event::ptr& event) -> void {
        if (const auto* group = dynamic_cast<const cldnn::ocl::ocl_events*>(event.get())) {
            for (const auto& member : group->get_events()) {
                self(self, member);
            }
        } else if (auto* native = dynamic_cast<cldnn::ocl::ocl_base_event*>(event.get()); native && native->get()()) {
            dependencies.push_back(native->get());
        } else {
            needs_marker = true;
        }
    };
    for (const auto& event : events) {
        collect(collect, event);
    }
    if (needs_marker || dependencies.empty()) {
        const auto marker = producer.enqueue_marker({}, true);
        dependencies.push_back(static_cast<cldnn::ocl::ocl_event&>(*marker).get());
    }
    producer.flush();
    return dependencies;
}

#endif

bool les_trace_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("MOE_LES_TRACE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool les_prediction_compare_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("OV_GPU_LES_PREDICT_COMPARE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

uint64_t les_device_time(cldnn::stream& stream) {
#ifdef OV_GPU_WITH_OCL_RT
    auto* native = dynamic_cast<cldnn::ocl::ocl_stream*>(&stream);
    OPENVINO_ASSERT(native, "LES tracing requires an OpenCL stream");
    auto* queue = native->get_cl_queue().get();
    cl_device_id device = nullptr;
    OPENVINO_ASSERT(clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr) == CL_SUCCESS, "LES trace cannot query queue device");
    cl_ulong device_time = 0;
    cl_ulong host_time = 0;
    OPENVINO_ASSERT(clGetDeviceAndHostTimer(device, &device_time, &host_time) == CL_SUCCESS, "LES trace requires device/host timer support");
    return device_time;
#else
    OPENVINO_THROW("LES tracing requires the OpenCL runtime");
#endif
}

void les_trace_interval(const char* kind, uint64_t start, uint64_t end) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    GPU_DEBUG_INFO << "[LES_TRACE] {\"kind\":\"" << kind << "\",\"start_ns\":" << start << ",\"end_ns\":" << end << "}" << std::endl;
}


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

uint64_t exec_count() {
    return g_exec_count.load(std::memory_order_relaxed);
}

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
                   << ", created_onednn_kernels=" << created_onednn_kernels.load(std::memory_order_relaxed)
                   << ", les_upload_chunks=" << les_upload_chunks.load(std::memory_order_relaxed)
                   << ", les_upload_bytes=" << les_upload_bytes.load(std::memory_order_relaxed)
                   << ", les_upload_read_ms=" << les_upload_read_ns.load(std::memory_order_relaxed) / 1000000
                   << ", les_waves=" << les_waves.load(std::memory_order_relaxed) << ", les_ready_pairs=" << les_ready_pairs.load(std::memory_order_relaxed)
                   << ", les_missing_pairs=" << les_missing_pairs.load(std::memory_order_relaxed)
                   << ", les_shared_pairs=" << les_shared_pairs.load(std::memory_order_relaxed)
                   << ", les_prediction_matches=" << les_prediction_matches.load(std::memory_order_relaxed)
                   << ", les_prediction_pairs=" << les_prediction_pairs.load(std::memory_order_relaxed)
                   << ", les_proxy_weight_initializations=" << les_proxy_weight_initializations.load(std::memory_order_relaxed)
                   << ", les_proxy_fc_ns=" << les_proxy_fc_ns.load(std::memory_order_relaxed)
                   << ", les_proxy_topk_ns=" << les_proxy_topk_ns.load(std::memory_order_relaxed)
                   << ", les_proxy_submit_ns=" << les_proxy_submit_ns.load(std::memory_order_relaxed) << std::endl;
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
        uint64_t bounce_ns = 0, sync_ns = 0, acquire_ns = 0, prep_ns = 0, read_wall_ns = 0, src_copy_ns = 0, post_ns = 0, acq_calls = 0, load_calls = 0;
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
    cur.bounce_ns = perf->bounce_copy_ns.load(std::memory_order_relaxed);
    cur.sync_ns = perf->sync_ns.load(std::memory_order_relaxed);
    cur.acquire_ns = perf->acquire_ns.load(std::memory_order_relaxed);
    cur.prep_ns = perf->prep_ns.load(std::memory_order_relaxed);
    cur.read_wall_ns = perf->read_wall_ns.load(std::memory_order_relaxed);
    cur.src_copy_ns = perf->src_copy_ns.load(std::memory_order_relaxed);
    cur.post_ns = perf->post_ns.load(std::memory_order_relaxed);
    cur.acq_calls = perf->acquire_calls.load(std::memory_order_relaxed);
    cur.load_calls = perf->load_calls.load(std::memory_order_relaxed);
    cur.grouped_fb = perf->grouped_fallbacks.load(std::memory_order_relaxed);
    cur.batched_fb = perf->batched_fallbacks.load(std::memory_order_relaxed);
    const uint64_t lookups = (cur.hits - prev.hits) + (cur.misses - prev.misses);
    const auto now = std::chrono::steady_clock::now();
    if (lookups != 0) {
        const uint64_t h = cur.hits - prev.hits;
        const uint64_t m = cur.misses - prev.misses;
        const double wall_ms = std::chrono::duration<double, std::milli>(now - prev_time).count();
        std::fprintf(
            stderr,
            "[OTD_INFER] idx=%llu lookups=%llu hits=%llu misses=%llu hit_rate=%.1f%% tensor_loads=%llu disk_io_ms=%.1f gpu_copy_ms=%.1f "
            "load_wall_ms=%.1f load_mb=%.1f grouped_fb=%llu batched_fb=%llu since_prev_infer_ms=%.1f "
            "sync_ms=%.1f acquire_ms=%.1f prep_ms=%.1f read_wall_ms=%.1f src_copy_ms=%.1f post_ms=%.1f acq_calls=%llu load_calls=%llu bounce_ms=%.1f\n",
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
            wall_ms,
            static_cast<double>(cur.sync_ns - prev.sync_ns) / 1e6,
            static_cast<double>(cur.acquire_ns - prev.acquire_ns) / 1e6,
            static_cast<double>(cur.prep_ns - prev.prep_ns) / 1e6,
            static_cast<double>(cur.read_wall_ns - prev.read_wall_ns) / 1e6,
            static_cast<double>(cur.src_copy_ns - prev.src_copy_ns) / 1e6,
            static_cast<double>(cur.post_ns - prev.post_ns) / 1e6,
            static_cast<unsigned long long>(cur.acq_calls - prev.acq_calls),
            static_cast<unsigned long long>(cur.load_calls - prev.load_calls),
            static_cast<double>(cur.bounce_ns - prev.bounce_ns) / 1e6);
        static uint64_t prev_hist[OtdPerfCounters::kLatBuckets] = {};
        std::string hist;
        for (size_t b = 0; b < OtdPerfCounters::kLatBuckets; b++) {
            const uint64_t v = perf->read_lat_hist[b].load(std::memory_order_relaxed);
            hist += (b ? "," : "") + std::to_string(v - prev_hist[b]);
            prev_hist[b] = v;
        }
        std::fprintf(stderr, "[OTD_LAT] idx=%llu read_lat_us_log2_hist=%s\n", static_cast<unsigned long long>(infer_idx), hist.c_str());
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
bool persistent_buffers_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("MOE_OTD_PERSISTENT_BUFS");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}
// MOE_OTD_PERSISTENT_BUFS=1: the host buffers a file slice is read into are recycled between batches instead of being allocated and zero filled each time
// Buffers are recycled by exact size (a different size would be reallocated and zero filled again, which is what the pool avoids) and the pool is bounded.
constexpr size_t kPayloadPoolMaxBytes = 128ull << 20;
std::mutex g_payload_pool_mutex;
std::map<size_t, std::vector<std::vector<uint8_t>>> g_payload_pool;
size_t g_payload_pool_bytes = 0;
std::vector<uint8_t> take_payload(size_t bytes) {
    if (persistent_buffers_enabled()) {
        std::lock_guard<std::mutex> lock(g_payload_pool_mutex);
        auto it = g_payload_pool.find(bytes);
        if (it != g_payload_pool.end() && !it->second.empty()) {
            auto v = std::move(it->second.back());
            it->second.pop_back();
            g_payload_pool_bytes -= bytes;
            return v;
        }
    }
    return std::vector<uint8_t>(bytes);
}
void give_back_payload(std::vector<uint8_t>&& v) {
    if (persistent_buffers_enabled() && !v.empty()) {
        std::lock_guard<std::mutex> lock(g_payload_pool_mutex);
        if (g_payload_pool_bytes + v.size() <= kPayloadPoolMaxBytes) {
            g_payload_pool_bytes += v.size();
            g_payload_pool[v.size()].push_back(std::move(v));
        }
    }
}
}  // namespace

void release_payload_pool() {
    std::lock_guard<std::mutex> lock(g_payload_pool_mutex);
    g_payload_pool.clear();
    g_payload_pool_bytes = 0;
}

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

bool ParallelWeightReader::try_read_scatter_direct(const Segment* segments, size_t count, size_t file_offset) {
    ensure_open();
#ifdef __linux__
    if (_force_direct || get_read_mode() == 2) {
        const int fd = open_direct();
        constexpr size_t A = 512;
        bool aligned = fd >= 0 && file_offset % A == 0 && count <= 64;
        size_t total = 0;
        for (size_t i = 0; aligned && i < count; i++) {
            aligned = reinterpret_cast<uintptr_t>(segments[i].dst) % A == 0 && segments[i].size % A == 0;
            total += segments[i].size;
        }
        if (aligned) {
            struct iovec iov[64];
            for (size_t i = 0; i < count; i++) {
                iov[i] = {segments[i].dst, segments[i].size};
            }
            const ssize_t n = ::preadv(fd, iov, static_cast<int>(count), static_cast<off_t>(file_offset));
            if (n == static_cast<ssize_t>(total)) {
                g_direct_ok.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            const int err = errno;
            if (g_direct_fail.fetch_add(1, std::memory_order_relaxed) == 0) {
                std::fprintf(stderr, "[OTD_READ] O_DIRECT preadv failed (n=%zd, errno=%d %s)\n", n, err, std::strerror(err));
            }
            errno = err;
        }
    }
#endif
    return false;
}

void ParallelWeightReader::read_scatter(const Segment* segments, size_t count, size_t file_offset) {
    if (try_read_scatter_direct(segments, count, file_offset)) {
        return;
    }
    size_t off = file_offset;
    for (size_t i = 0; i < count; i++) {
        read(segments[i].dst, segments[i].size, off);
        off += segments[i].size;
    }
}

bool ParallelWeightReader::read_window(char* aligned_buf, size_t capacity, size_t file_offset, size_t size, size_t& skew) {
    ensure_open();
#ifdef __linux__
    if (!(_force_direct || get_read_mode() == 2)) {
        return false;
    }
    const int fd = open_direct();
    constexpr size_t A = 4096;
    if (fd < 0 || reinterpret_cast<uintptr_t>(aligned_buf) % A != 0) {
        return false;
    }
    const size_t a0 = file_offset & ~(A - 1);
    const size_t a1 = (file_offset + size + A - 1) & ~(A - 1);
    if (a1 - a0 > capacity) {
        return false;
    }
    const size_t need = file_offset + size - a0;
    size_t done = 0;
    while (done < need) {
        const ssize_t n = ::pread(fd, aligned_buf + done, (a1 - a0) - done, static_cast<off_t>(a0 + done));
        if (n <= 0) {
            return false;
        }
        done += static_cast<size_t>(n);
    }
    skew = file_offset - a0;
    g_direct_ok.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    return false;
#endif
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
                // EXPERIMENT (MOE_OTD_SPLIT_READ=<k>): one expert block is read as k page-aligned pieces by k threads at once (a higher queue depth per expert)
                static const size_t split = [] {
                    const char* v = std::getenv("MOE_OTD_SPLIT_READ");
                    return (v && *v) ? static_cast<size_t>(std::max(1, std::atoi(v))) : size_t{1};
                }();
                if (split > 1 && size >= split * A) {
                    const size_t chunk = ((size / split) + A - 1) / A * A;
                    std::atomic<bool> all_ok{true};
                    std::vector<std::thread> helpers;
                    for (size_t c = 1; c < split && c * chunk < size; ++c) {
                        const size_t off = c * chunk, len = std::min(chunk, size - off);
                        helpers.emplace_back([&, off, len] {
                            if (!pread_at_least(dst + off, len, len, file_offset + off)) {
                                all_ok.store(false);
                            }
                        });
                    }
                    const size_t first = std::min(chunk, size);
                    if (!pread_at_least(dst, first, first, file_offset)) {
                        all_ok.store(false);
                    }
                    for (auto& t : helpers) {
                        t.join();
                    }
                    if (all_ok.load()) {
                        g_direct_ok.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                } else if (pread_at_least(dst, size, size, file_offset)) {
                    g_direct_ok.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            } else {
                const size_t a0 = file_offset & ~(A - 1);
                const size_t a1 = (file_offset + size + A - 1) & ~(A - 1);
                // MOE_OTD_PERSISTENT_BUFS=1: a per-thread aligned bounce buffer that is kept between reads instead of a fresh allocation per read
                // (fresh pages are charged to the memory cgroup and zeroed on every read, which under memory pressure runs the page reclaim on the reading
                // thread)
                if (persistent_buffers_enabled()) {
                    thread_local std::vector<uint8_t> tl_bounce;
                    const size_t need = a1 - a0 + A;
                    if (tl_bounce.size() < need) {
                        tl_bounce.resize(need);
                    }
                    auto* b = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(tl_bounce.data()) + A - 1) / A * A);
                    if (pread_at_least(b, file_offset + size - a0, a1 - a0, a0)) {
                        std::memcpy(dst, b + (file_offset - a0), size);
                        g_direct_bounce.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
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
        const uint8_t* src = nullptr;  // where the bytes ended up (payload, or inside the aligned O_DIRECT window of it)
    };
    static const bool window_read = [] {
        const char* v = std::getenv("MOE_OTD_WINDOW_READ");
        return v && std::atoi(v) != 0;
    }();
    static const bool into_slot = [] {
        const char* v = std::getenv("MOE_OTD_READ_INTO_SLOT");
        return v && std::atoi(v) != 0;
    }();

    auto ns_since = [](std::chrono::steady_clock::time_point t) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count());
    };
    for (size_t begin = 0; begin < index_and_slot.size(); begin += kMaxJobsPerBatch) {
        const size_t end = std::min(index_and_slot.size(), begin + kMaxJobsPerBatch);
        const auto prep_start = std::chrono::steady_clock::now();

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
                // MOE_OTD_WINDOW_READ=1 (with O_DIRECT): the 4096-aligned window is read straight into the payload and copied to the device from there, no
                // bounce memcpy
                const size_t payload_bytes = (window_read && !direct_dst && tensor.transpose_rows == 0) ? tensor.slice_size + 3 * 4096 : tensor.slice_size;
                tasks.push_back({&tensor, src_offset, direct_dst ? std::vector<uint8_t>() : take_payload(payload_bytes), direct_dst, 0, nullptr});
            }
        }

        std::exception_ptr first_error;
        std::mutex error_mutex;
        if (perf) {
            perf->prep_ns.fetch_add(ns_since(prep_start), std::memory_order_relaxed);
        }
        const auto read_start = std::chrono::steady_clock::now();
        auto read_one = [&](size_t i) {
            auto& task = tasks[i];
            try {
                const auto t0 = std::chrono::steady_clock::now();
                bool done = false;
                if (window_read && !task.direct_dst && task.tensor->transpose_rows == 0) {
                    auto* base = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(task.payload.data()) + 4095) / 4096 * 4096);
                    const size_t cap = task.payload.size() - static_cast<size_t>(base - reinterpret_cast<char*>(task.payload.data()));
                    size_t skew = 0;
                    if (weight_reader.read_window(base, cap, task.src_offset, task.tensor->slice_size, skew)) {
                        task.src = reinterpret_cast<const uint8_t*>(base) + skew;
                        done = true;
                    }
                }
                if (!done) {
                    weight_reader.read(task.direct_dst ? task.direct_dst : reinterpret_cast<char*>(task.payload.data()),
                                       task.tensor->slice_size,
                                       task.src_offset);
                    transpose_slice(task.payload, *task.tensor);
                    task.src = task.payload.data();
                }
                task.io_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                if (perf) {
                    perf->add_read_latency_ns(task.io_ns);
                }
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
        if (perf) {
            perf->read_wall_ns.fetch_add(ns_since(read_start), std::memory_order_relaxed);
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
                    const auto sc0 = std::chrono::steady_clock::now();
                    tensor.slots->copy_from(exec_stream, *tensor.source, index * tensor.slice_size, slot * tensor.slice_size, tensor.slice_size, blocking);
                    if (perf) {
                        perf->src_copy_ns.fetch_add(ns_since(sc0), std::memory_order_relaxed);
                    }
                    continue;
                }
                auto& task = tasks[next_task++];
                const auto t1 = std::chrono::steady_clock::now();
                if (!task.direct_dst) {
                    tensor.slots->copy_from(exec_stream, task.src, 0, slot * tensor.slice_size, tensor.slice_size, true);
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
        for (auto& task : tasks) {
            give_back_payload(std::move(task.payload));
        }
    }
}

std::vector<cldnn::event::ptr> fill_weights_memory_async(cldnn::stream& transfer_stream,
                                                         ParallelWeightReader& weight_reader,
                                                         const std::vector<SlicedTensor>& tensors,
                                                         const std::vector<uint32_t>& experts,
                                                         const std::vector<size_t>& slots,
                                                         uint64_t* uploaded_bytes,
                                                         LookaheadStagingPool* staging_pool,
                                                         bool defer_completion,
                                                         const cl::CommandQueue* copy_queue) {
    OPENVINO_ASSERT(!defer_completion || staging_pool, "Deferred LES uploads require persistent staging");
    constexpr size_t chunk_bytes = LookaheadStagingPool::chunk_bytes;
    struct ReadPlan {
        cldnn::memory::ptr memory;
        cldnn::memory::ptr source_memory;
        size_t source;
        size_t destination;
        size_t bytes;
        const SlicedTensor* tensor;
    };
    OPENVINO_ASSERT(experts.size() == slots.size(), "Invalid LES upload plan");
    std::vector<ReadPlan> plans;
    for (size_t index = 0; index < experts.size(); ++index) {
        for (const auto& tensor : tensors) {
            const auto& memory = tensor.slots;
            const auto bytes = tensor.slice_size;
            if (bytes == 0) {
                continue;
            }
            const auto file_size = tensor.source ? tensor.source->size() : weight_reader.file_size();
            const auto base = tensor.source ? 0 : tensor.file_offset;
            OPENVINO_ASSERT(base <= file_size && experts[index] < (file_size - base) / bytes, "LES source offset overflow");
            const auto source = base + experts[index] * bytes;
            OPENVINO_ASSERT(slots[index] < memory->size() / bytes, "LES upload outside physical slot buffer");
            plans.push_back({memory, tensor.source, source, slots[index] * bytes, bytes, &tensor});
        }
    }
    LookaheadStagingPool local_pool;
    auto& pool = staging_pool ? *staging_pool : local_pool;
    auto& staging = pool.chunks;
    std::vector<cldnn::event::ptr> events;
    std::vector<cldnn::event::ptr> device_uploads;
    auto& cursor = pool.cursor;
    std::exception_ptr error;
    auto* perf = get_perf_counters();
    const auto flush = [&] {
#ifdef OV_GPU_WITH_OCL_RT
        if (copy_queue) {
            copy_queue->flush();
            return;
        }
#endif
        transfer_stream.flush();
    };
    const auto copy = [&](const ReadPlan& plan, const void* host, size_t source, size_t destination, size_t bytes) -> cldnn::event::ptr {
#ifdef OV_GPU_WITH_OCL_RT
        if (copy_queue) {
            const auto& usm = dynamic_cast<const cldnn::ocl::ocl_stream&>(transfer_stream).get_usm_helper();
            const auto* src_buffer = dynamic_cast<const cldnn::ocl::gpu_buffer*>(plan.source_memory.get());
            const auto* dst_buffer = dynamic_cast<const cldnn::ocl::gpu_buffer*>(plan.memory.get());
            cl::Event completion;
            if (src_buffer && dst_buffer) {
                copy_queue->enqueueCopyBuffer(src_buffer->get_buffer(), dst_buffer->get_buffer(), source, destination, bytes, nullptr, &completion);
            } else if (src_buffer) {
                auto* dst = static_cast<uint8_t*>(plan.memory->buffer_ptr()) + destination;
                if (plan.memory->get_allocation_type() == cldnn::allocation_type::usm_device) {
                    std::vector<uint8_t> bridge(bytes);
                    copy_queue->enqueueReadBuffer(src_buffer->get_buffer(), CL_TRUE, source, bytes, bridge.data());
                    usm.enqueue_memcpy(*copy_queue, dst, bridge.data(), bytes, true, nullptr, &completion);
                } else {
                    copy_queue->enqueueReadBuffer(src_buffer->get_buffer(), CL_FALSE, source, bytes, dst, nullptr, &completion);
                }
            } else {
                const auto* src = plan.source_memory ? static_cast<const uint8_t*>(plan.source_memory->buffer_ptr()) + source : host;
                if (dst_buffer) {
                    if (plan.source_memory && plan.source_memory->get_allocation_type() == cldnn::allocation_type::usm_device) {
                        std::vector<uint8_t> bridge(bytes);
                        usm.enqueue_memcpy(*copy_queue, bridge.data(), src, bytes, true);
                        copy_queue->enqueueWriteBuffer(dst_buffer->get_buffer(), CL_TRUE, destination, bytes, bridge.data(), nullptr, &completion);
                    } else {
                        copy_queue->enqueueWriteBuffer(dst_buffer->get_buffer(), CL_FALSE, destination, bytes, src, nullptr, &completion);
                    }
                } else {
                    auto* dst = static_cast<uint8_t*>(plan.memory->buffer_ptr()) + destination;
                    usm.enqueue_memcpy(*copy_queue, dst, src, bytes, false, nullptr, &completion);
                }
            }
            return std::make_shared<cldnn::ocl::ocl_event>(completion);
        }
#endif
        return plan.source_memory ? plan.memory->copy_from(transfer_stream, *plan.source_memory, source, destination, bytes, false)
                                  : plan.memory->copy_from(transfer_stream, host, source, destination, bytes, false);
    };
    try {
        for (const auto& plan : plans) {
            if (plan.source_memory) {
                auto& upload = device_uploads.emplace_back();
                upload = copy(plan, nullptr, plan.source, plan.destination, plan.bytes);
                events.push_back(upload);
                if (uploaded_bytes) {
                    *uploaded_bytes += plan.bytes;
                }
                flush();
                continue;
            }
            // A streamed scale is stored [expert, N, groups] and consumed as [expert, groups, N]: read the slice whole and transpose it, as
            // fill_weights_memory() and the batched loads do
            std::vector<uint8_t> transposed;
            if (plan.tensor->transpose_rows != 0) {
                transposed.resize(plan.bytes);
                weight_reader.read(reinterpret_cast<char*>(transposed.data()), plan.bytes, plan.source);
                transpose_slice(transposed, *plan.tensor);
            }
            for (size_t offset = 0; offset < plan.bytes;) {
                auto& buffer = staging[cursor++ % staging.size()];
                if (buffer.upload) {
                    buffer.upload->wait();
                    buffer.upload.reset();
                }
                auto bytes = std::min(chunk_bytes, plan.bytes - offset);
                if (!buffer.memory) {
                    buffer.memory = plan.memory->get_engine()->allocate_memory(
                        cldnn::layout{cldnn::data_types::u8, cldnn::format::bfyx, {1, 1, 1, static_cast<int32_t>(chunk_bytes)}},
                        cldnn::allocation_type::usm_host,
                        false);
                }
                cldnn::mem_lock<uint8_t, cldnn::mem_lock_type::write> payload(buffer.memory, transfer_stream);
                const auto read_start = les_trace_enabled() ? les_device_time(transfer_stream) : 0;
                const auto host_read_start = perf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!transposed.empty()) {
                    std::memcpy(payload.data(), transposed.data() + offset, bytes);
                } else {
                    weight_reader.read(reinterpret_cast<char*>(payload.data()), bytes, plan.source + offset);
                }
                if (perf) {
                    perf->les_upload_read_ns.fetch_add(
                        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - host_read_start).count()),
                        std::memory_order_relaxed);
                }
                if (les_trace_enabled()) {
                    les_trace_interval("read", read_start, les_device_time(transfer_stream));
                }
                buffer.upload = copy(plan, payload.data(), 0, plan.destination + offset, bytes);
                OPENVINO_ASSERT(buffer.upload, "LES upload did not return a completion event");
                events.push_back(buffer.upload);
                if (uploaded_bytes) {
                    *uploaded_bytes += bytes;
                }
                flush();
                if (perf) {
                    perf->les_upload_chunks.fetch_add(1, std::memory_order_relaxed);
                    perf->les_upload_bytes.fetch_add(bytes, std::memory_order_relaxed);
                }
                offset += bytes;
            }
        }
    } catch (...) {
        error = std::current_exception();
    }
    if (defer_completion && !error) {
        return events;
    }
    for (auto& buffer : staging) {
        if (buffer.upload) {
            try {
                buffer.upload->wait();
                buffer.upload.reset();
            } catch (...) {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
    }
    for (const auto& event : device_uploads) {
        try {
            if (event) {
                event->wait();
            }
        } catch (...) {
            if (!error) {
                error = std::current_exception();
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return events;
}

}  // namespace ov::intel_gpu::ocl::moe_otd
