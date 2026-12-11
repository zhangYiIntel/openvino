// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "moe_otd_runtime.hpp"

namespace ov::intel_gpu::ocl::moe_otd {

/// One layer of a pack file: the six pieces an expert needs (gate/up/down weights and scales, scales already transposed to byfx)
/// stored back to back as one block, so that a miss costs one read instead of six.
struct PackLayer {
    static constexpr size_t kPieces = 6;
    size_t num_expert = 0;
    size_t block_size = 0;   // bytes per expert, a multiple of 4096
    size_t data_offset = 0;  // of expert 0 in the pack file, a multiple of 4096
    std::array<size_t, kPieces> piece_offset{};
    std::array<size_t, kPieces> piece_size{};
};

/// An experimental re-layout of the routed experts of a weights file (MOE_OTD_PACK=<path>, Linux only).
/// `<path>` holds the blocks, `<path>.idx` one text line per layer: `<weights file size> <key> <num_expert> <block_size> <data_offset> {<piece offset> <piece size>}x6`
/// where the key is the file offset of the gate weights of the layer. With MOE_OTD_PACK_WRITE=1 a layer that is not in the index is packed from
/// the weights file the first time it loads an expert (slow, once); otherwise such a layer reads the weights file as usual.
/// Needs the streamed scales (they are implied by MOE_OTD_PACK).
class PackFile {
public:
    /// nullptr when MOE_OTD_PACK is not set or the platform is not supported
    static PackFile* get();

    std::optional<PackLayer> find(size_t key, size_t weights_file_size);
    bool can_write() const {
        return _can_write;
    }
    /// `pieces`: gate w, gate scale, up w, up scale, down w, down scale, all read from the weights file (`file_offset`), the scales transposed as marked
    PackLayer write_layer(size_t key, size_t weights_file_size, size_t num_expert, const std::vector<SlicedTensor>& pieces, ParallelWeightReader& weights_reader);
    ParallelWeightReader& reader() {
        return *_reader;
    }

private:
    explicit PackFile(std::string path);
    std::string _path;
    bool _can_write = false;
    std::mutex _mutex;
    std::map<std::pair<size_t, size_t>, PackLayer> _layers;
    std::unique_ptr<ParallelWeightReader> _reader;
    int _fd = -1;
    size_t _end = 0;
};

/// fill_weights_memory_batch for a packed layer: one read per expert, then the six pieces are copied to their slot buffers (`slots`, in the order of PackLayer)
void fill_packed_batch(cldnn::stream& exec_stream,
                       ParallelWeightReader& pack_reader,
                       const PackLayer& layer,
                       const std::array<cldnn::memory::ptr, PackLayer::kPieces>& slots,
                       const std::vector<std::pair<size_t, size_t>>& index_and_slot);

/// Whether the slot buffers can be written by the host directly
bool slots_host_writable(const std::array<cldnn::memory::ptr, PackLayer::kPieces>& slots);

/// fill_packed_batch without the intermediate buffer and the device copies: the six pieces of an expert are read with one vectored read
/// straight into its slot of the six (host accessible: usm_host / usm_shared) slot buffers.
/// The host overwrites the slots without ordering against the device queue: the caller must have drained the queue since the kernels that
/// read the evicted experts were enqueued (every expert acquisition does: it reads the routing back after a finish / blocking copy).
void fill_packed_batch_into_slots(ParallelWeightReader& pack_reader,
                                  const PackLayer& layer,
                                  const std::array<cldnn::memory::ptr, PackLayer::kPieces>& slots,
                                  const std::vector<std::pair<size_t, size_t>>& index_and_slot);

}  // namespace ov::intel_gpu::ocl::moe_otd
