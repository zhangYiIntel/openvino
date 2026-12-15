// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_otd_pack.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

#ifdef __linux__
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

namespace {
std::atomic<int> g_scatter_mode{0};  // 0: try the direct vectored read, 1: it fails on these slots, use the bounce buffer
constexpr size_t kAlign = 4096;
size_t align_up(size_t v) {
    return (v + kAlign - 1) / kAlign * kAlign;
}
}  // namespace

PackFile* PackFile::get() {
#ifdef __linux__
    static PackFile* instance = []() -> PackFile* {
        const char* path = std::getenv("MOE_OTD_PACK");
        return path && *path ? new PackFile(path) : nullptr;
    }();
    return instance;
#else
    return nullptr;
#endif
}

PackFile::PackFile(std::string path) : _path(std::move(path)) {
    const char* write = std::getenv("MOE_OTD_PACK_WRITE");
    _can_write = write && std::atoi(write) != 0;
    std::ifstream idx(_path + ".idx");
    std::string line;
    while (std::getline(idx, line)) {
        std::istringstream in(line);
        size_t weights_size = 0, key = 0;
        PackLayer layer;
        if (!(in >> weights_size >> key >> layer.num_expert >> layer.block_size >> layer.data_offset)) {
            continue;
        }
        bool ok = true;
        for (size_t i = 0; i < PackLayer::kPieces; i++) {
            ok = ok && static_cast<bool>(in >> layer.piece_offset[i] >> layer.piece_size[i]);
        }
        if (ok) {
            _layers[{weights_size, key}] = layer;
            _end = std::max(_end, layer.data_offset + layer.num_expert * layer.block_size);
        }
    }
    // The blocks are 4096-aligned: read them around the page cache, which would otherwise be thrashed by the 2 MB reads under memory pressure
    const char* direct = std::getenv("MOE_OTD_PACK_DIRECT");
    _reader = std::make_unique<ParallelWeightReader>(_path, !direct || std::atoi(direct) != 0);
}

std::optional<PackLayer> PackFile::find(size_t key, size_t weights_file_size) {
    std::lock_guard<std::mutex> lock(_mutex);
    const auto it = _layers.find({weights_file_size, key});
    return it == _layers.end() ? std::nullopt : std::optional<PackLayer>(it->second);
}

PackLayer PackFile::write_layer(size_t key, size_t weights_file_size, size_t num_expert, const std::vector<SlicedTensor>& pieces, ParallelWeightReader& weights_reader) {
#ifdef __linux__
    OPENVINO_ASSERT(pieces.size() == PackLayer::kPieces, "OTD pack: expected ", PackLayer::kPieces, " pieces, got ", pieces.size());
    std::lock_guard<std::mutex> lock(_mutex);
    if (const auto it = _layers.find({weights_file_size, key}); it != _layers.end()) {
        return it->second;
    }
    if (_fd < 0) {
        _fd = ::open(_path.c_str(), O_WRONLY | O_CREAT, 0644);
        OPENVINO_ASSERT(_fd >= 0, "OTD pack: cannot open ", _path, " for writing");
    }
    PackLayer layer;
    layer.num_expert = num_expert;
    size_t off = 0;
    for (size_t i = 0; i < PackLayer::kPieces; i++) {
        layer.piece_offset[i] = off;
        layer.piece_size[i] = pieces[i].slice_size;
        off += pieces[i].slice_size;
    }
    layer.block_size = align_up(off);
    layer.data_offset = align_up(_end);
    const auto t0 = std::chrono::steady_clock::now();
    std::mutex error_mutex;
    std::exception_ptr first_error;
    ov::parallel_for(num_expert, [&](size_t e) {
        try {
            std::vector<uint8_t> block(layer.block_size, 0);
            for (size_t i = 0; i < PackLayer::kPieces; i++) {
                std::vector<uint8_t> piece(pieces[i].slice_size);
                weights_reader.read(reinterpret_cast<char*>(piece.data()), piece.size(), pieces[i].file_offset + e * pieces[i].slice_size);
                transpose_slice(piece, pieces[i]);
                std::memcpy(block.data() + layer.piece_offset[i], piece.data(), piece.size());
            }
            const auto written = ::pwrite(_fd, block.data(), block.size(), static_cast<off_t>(layer.data_offset + e * layer.block_size));
            OPENVINO_ASSERT(written == static_cast<ssize_t>(block.size()), "OTD pack: write to ", _path, " failed");
        } catch (...) {
            std::lock_guard<std::mutex> l(error_mutex);
            if (!first_error) {
                first_error = std::current_exception();
            }
        }
    });
    if (first_error) {
        std::rethrow_exception(first_error);
    }
    ::fsync(_fd);
    _end = layer.data_offset + num_expert * layer.block_size;
    _layers[{weights_file_size, key}] = layer;
    std::ofstream idx(_path + ".idx", std::ios::app);
    idx << weights_file_size << ' ' << key << ' ' << layer.num_expert << ' ' << layer.block_size << ' ' << layer.data_offset;
    for (size_t i = 0; i < PackLayer::kPieces; i++) {
        idx << ' ' << layer.piece_offset[i] << ' ' << layer.piece_size[i];
    }
    idx << '\n';
    std::fprintf(stderr, "[OTD_PACK] layer key=%zu packed: %zu experts x %zu bytes in %.1f s\n", key, num_expert, layer.block_size,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return layer;
#else
    OPENVINO_THROW("OTD pack files are supported on Linux only");
#endif
}

void fill_packed_batch(cldnn::stream& exec_stream,
                       ParallelWeightReader& pack_reader,
                       const PackLayer& layer,
                       const std::array<cldnn::memory::ptr, PackLayer::kPieces>& slots,
                       const std::vector<std::pair<size_t, size_t>>& index_and_slot) {
    auto* perf = get_perf_counters();
    constexpr size_t kMaxJobsPerBatch = 16;
    for (size_t begin = 0; begin < index_and_slot.size(); begin += kMaxJobsPerBatch) {
        const size_t end = std::min(index_and_slot.size(), begin + kMaxJobsPerBatch);
        // Page-aligned destinations let the direct reads go straight into the buffers
        std::vector<std::vector<uint8_t>> storage(end - begin);
        std::vector<uint8_t*> blocks(end - begin);
        std::vector<uint64_t> io_ns(end - begin, 0);
        std::mutex error_mutex;
        std::exception_ptr first_error;
        auto read_one = [&](size_t j) {
            try {
                storage[j].resize(layer.block_size + kAlign);
                blocks[j] = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(storage[j].data()) + kAlign - 1) / kAlign * kAlign);
                const auto t0 = std::chrono::steady_clock::now();
                pack_reader.read(reinterpret_cast<char*>(blocks[j]), layer.block_size, layer.data_offset + index_and_slot[begin + j].first * layer.block_size);
                io_ns[j] = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            } catch (...) {
                std::lock_guard<std::mutex> l(error_mutex);
                if (!first_error) {
                    first_error = std::current_exception();
                }
            }
        };
        const auto read_start = std::chrono::steady_clock::now();
        if (blocks.size() > 1) {
            ov::parallel_for(blocks.size(), read_one);
        } else {
            read_one(0);
        }
        if (perf) {
            perf->read_wall_ns.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - read_start).count()),
                std::memory_order_relaxed);
        }
        if (first_error) {
            std::rethrow_exception(first_error);
        }
        for (size_t j = 0; j < blocks.size(); j++) {
            const size_t slot = index_and_slot[begin + j].second;
            const auto t1 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < PackLayer::kPieces; i++) {
                const size_t size = layer.piece_size[i];
                slots[i]->copy_from(exec_stream, blocks[j] + layer.piece_offset[i], 0, slot * size, size, true);
            }
            if (perf) {
                const auto t2 = std::chrono::steady_clock::now();
                perf->disk_io_ns.fetch_add(io_ns[j], std::memory_order_relaxed);
                perf->gpu_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()), std::memory_order_relaxed);
                perf->tensor_load_count.fetch_add(PackLayer::kPieces, std::memory_order_relaxed);
            }
        }
    }
}

bool slots_host_writable(const std::array<cldnn::memory::ptr, PackLayer::kPieces>& slots) {
    return std::all_of(slots.begin(), slots.end(), [](const cldnn::memory::ptr& mem) {
        if (!mem || !mem->buffer_ptr()) {
            return false;
        }
        const auto type = mem->get_allocation_type();
        return type == cldnn::allocation_type::usm_host || type == cldnn::allocation_type::usm_shared;
    });
}

void fill_packed_batch_into_slots(ParallelWeightReader& pack_reader,
                                  const PackLayer& layer,
                                  const std::array<cldnn::memory::ptr, PackLayer::kPieces>& slots,
                                  const std::vector<std::pair<size_t, size_t>>& index_and_slot) {
    auto* perf = get_perf_counters();
    std::mutex error_mutex;
    std::exception_ptr first_error;
    std::atomic<uint64_t> io_ns{0};
    auto read_one = [&](size_t j) {
        try {
            const size_t expert = index_and_slot[j].first;
            const size_t slot = index_and_slot[j].second;
            ParallelWeightReader::Segment segments[PackLayer::kPieces];
            for (size_t i = 0; i < PackLayer::kPieces; i++) {
                segments[i] = {static_cast<char*>(slots[i]->buffer_ptr()) + slot * layer.piece_size[i], layer.piece_size[i]};
            }
            const auto t0 = std::chrono::steady_clock::now();
            const size_t block_offset = layer.data_offset + expert * layer.block_size;
            // The pieces are stored one after the other at the start of the block. First try to have the device DMA them straight into the slots;
            // memory that cannot be pinned (usm_host of the iGPU: EFAULT) switches every later read to an aligned bounce buffer, whose copy
            // into the slots then runs on the reading thread instead of one device copy per piece on the calling thread.
            if (g_scatter_mode.load(std::memory_order_relaxed) == 0) {
                if (pack_reader.try_read_scatter_direct(segments, PackLayer::kPieces, block_offset)) {
                    const auto read_ns =
                        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                    io_ns.fetch_add(read_ns, std::memory_order_relaxed);
                    if (perf) {
                        perf->add_read_latency_ns(read_ns);
                    }
                    return;
                }
                g_scatter_mode.store(1, std::memory_order_relaxed);
            }
            thread_local std::vector<uint8_t> bounce;
            bounce.resize(layer.block_size + kAlign);
            auto* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(bounce.data()) + kAlign - 1) / kAlign * kAlign);
            pack_reader.read(reinterpret_cast<char*>(aligned), layer.block_size, block_offset);
            const auto t_read_end = std::chrono::steady_clock::now();
            for (size_t i = 0; i < PackLayer::kPieces; i++) {
                std::memcpy(segments[i].dst, aligned + layer.piece_offset[i], segments[i].size);
            }
            const auto t_end = std::chrono::steady_clock::now();
            io_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t0).count()), std::memory_order_relaxed);
            if (perf) {
                perf->add_read_latency_ns(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_read_end - t0).count()));
                perf->bounce_copy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_read_end).count()),
                                               std::memory_order_relaxed);
            }
        } catch (...) {
            std::lock_guard<std::mutex> l(error_mutex);
            if (!first_error) {
                first_error = std::current_exception();
            }
        }
    };
    const auto read_start = std::chrono::steady_clock::now();
    if (index_and_slot.size() > 1) {
        ov::parallel_for(index_and_slot.size(), read_one);
    } else if (index_and_slot.size() == 1) {
        read_one(0);
    }
    if (perf) {
        perf->read_wall_ns.fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - read_start).count()),
            std::memory_order_relaxed);
    }
    if (first_error) {
        std::rethrow_exception(first_error);
    }
    if (perf) {
        perf->disk_io_ns.fetch_add(io_ns.load(), std::memory_order_relaxed);
        perf->tensor_load_count.fetch_add(PackLayer::kPieces * index_and_slot.size(), std::memory_order_relaxed);
    }
}

}  // namespace ov::intel_gpu::ocl::moe_otd
