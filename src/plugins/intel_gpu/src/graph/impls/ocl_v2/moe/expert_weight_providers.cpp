// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "expert_weight_providers.hpp"

#include <algorithm>
#include <chrono>

#include <unordered_map>
#include <utility>

// moe_otd_runtime.hpp is not self-contained: it relies on cldnn graph/runtime
// types (typed_primitive_inst, data_type_traits) being visible at include time.
// primitive_ocl_base.hpp is the established prelude that brings them in.
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "moe_otd_runtime.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_stream.hpp"
#endif

namespace ov::intel_gpu::ocl::moe {

bool is_per_expert(const cldnn::layout& layout, size_t num_expert) {
    return layout.is_static() && layout.count() > 1 && !layout.get_shape().empty() && layout.get_shape()[0] == num_expert;
}

bool has_contiguous_expert_slices(const cldnn::layout& layout, size_t num_expert) {
    return cldnn::format::is_simple_data_format(layout.format) && layout.format.order().front() == 'b' && layout.bytes_count() % num_expert == 0;
}

cldnn::layout get_slot_layout(const cldnn::layout& input, size_t capacity, size_t num_expert) {
    OPENVINO_ASSERT(has_contiguous_expert_slices(input, num_expert), "OTD: expert slices of ", input.to_short_string(), " are not contiguous");
    auto slots_shape = input.get_shape();
    slots_shape[0] = capacity;
    return cldnn::layout(slots_shape, input.data_type, input.format);
}

std::optional<ExpertSlotLease> ResidentExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                      const RoutedWeightViews& /*inputs*/,
                                                                                      const RoutedWeightViews& /*slots*/,
                                                                                      cldnn::stream& /*stream*/) {
    // Resident: identity mapping, always succeeds.
    return std::vector<size_t>(experts.begin(), experts.end());
}

size_t ResidentExpertWeightProvider::acquire_one(uint32_t expert,
                                                 const RoutedWeightViews& /*inputs*/,
                                                 const RoutedWeightViews& /*slots*/,
                                                 cldnn::stream& /*stream*/) {
    return expert;
}

OffloadExpertWeightProvider::OffloadExpertWeightProvider(size_t capacity,
                                                         const cldnn::MOECompressed::Config& config,
                                                         std::vector<size_t> weight_bin_offsets,
                                                         std::filesystem::path weights_path)
    : _capacity(capacity),
      _config(config),
      _weight_bin_offsets(std::move(weight_bin_offsets)),
      _weights_path(std::move(weights_path)),
      _cache(std::make_shared<LRUCache>(capacity)),
      _weight_reader(_weights_path) {}

void OffloadExpertWeightProvider::bind(cldnn::moe_weights& resident) {
    _resident = &resident;
    RoutedWeightViews views;
    views.weight[0] = resident.gate_w;
    views.weight[1] = resident.up_w;
    views.weight[2] = resident.down_w;
    configure_routed_views(views, views);
    _cache->set_initialized();
    _bound = true;
    GPU_DEBUG_TRACE << "MOE OTD bind: resident_slots=" << _capacity << " total_experts=" << _config.num_expert
                    << " shared_expert=" << (_config.num_shared_expert > 0 ? 1 : 0) << std::endl;
}

void OffloadExpertWeightProvider::reset_cache_if_slots_changed(const RoutedWeightViews& slots) {
    std::vector<const void*> handles;
    for (size_t i = 0; i < 3; i++) {
        for (const auto& mem : {slots.weight[i], slots.scale[i], slots.zp[i]}) {
            if (mem) {
                handles.push_back(mem->get_internal_params().mem);
            }
        }
    }
    if (handles != _slot_handles) {
        _slot_handles = std::move(handles);
        _cache = std::make_shared<LRUCache>(_capacity);
        _cache->set_initialized();
        _cache->set_name(_metrics_name);
    }
}

std::vector<moe_otd::SlicedTensor> OffloadExpertWeightProvider::make_sliced_tensors(const RoutedWeightViews& inputs, const RoutedWeightViews& slots) const {
    OPENVINO_ASSERT(_weight_bin_offsets.size() == cldnn::moe_3gemm_fused_compressed::serialized_weight_offset_count, "Unexpected number of MOE weight offsets");
    const size_t num_expert = _config.num_expert;
    // The weights (and the scales that are file views) are streamed as stored in the weights file, the other scales and the zero points are copied as converted by the pipeline
    std::vector<moe_otd::SlicedTensor> tensors;
    for (size_t i = 0; i < 3; i++) {
        if (slots.weight[i]) {
            tensors.push_back({slots.weight[i], slots.weight[i]->get_layout().bytes_count() / num_expert, nullptr, _weight_bin_offsets[i]});
        }
        if (slots.scale[i] && is_scale_streamed(i)) {
            // The IR stores a scale as [expert, N, groups], the graph consumes it as byfx ([expert, groups, N])
            const auto& shape = slots.scale[i]->get_layout().get_shape();
            OPENVINO_ASSERT(shape.size() == 3, "OTD: unexpected shape of a streamed scale: ", shape);
            moe_otd::SlicedTensor scale{slots.scale[i], slots.scale[i]->get_layout().bytes_count() / num_expert, nullptr, _weight_bin_offsets[3 + i]};
            scale.transpose_rows = shape[1];
            scale.transpose_cols = shape[2];
            scale.element_size = cldnn::data_type_traits::size_of(slots.scale[i]->get_layout().data_type);
            tensors.push_back(scale);
        }
        for (const auto& [slot_mem, source] : {std::pair{is_scale_streamed(i) ? nullptr : slots.scale[i], inputs.scale[i]}, std::pair{slots.zp[i], inputs.zp[i]}}) {
            if (slot_mem) {
                tensors.push_back({slot_mem, source->get_layout().bytes_count() / num_expert, source});
            }
        }
    }
    return tensors;
}

void OffloadExpertWeightProvider::load(uint32_t expert, size_t slot, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    load_batch({{expert, slot}}, inputs, slots, stream);
}

void OffloadExpertWeightProvider::load_batch(const std::vector<std::pair<size_t, size_t>>& expert_and_slot,
                                             const RoutedWeightViews& inputs,
                                             const RoutedWeightViews& slots,
                                             cldnn::stream& stream) {
    if (expert_and_slot.empty()) {
        return;
    }
    // DIAGNOSTIC MOE_OTD_SKIP_LOAD=1: the experts are marked loaded without reading anything (the output is garbage). The lookups and the LRU
    // go on as usual, so the time of the rest of the model (compute, routing, host sync) can be measured without the loads.
    static const bool skip_load = [] {
        const char* v = std::getenv("MOE_OTD_SKIP_LOAD");
        return v && std::atoi(v) != 0;
    }();
    if (skip_load) {
        return;
    }
    if (auto* perf = moe_otd::get_perf_counters()) {
        perf->load_calls.fetch_add(1, std::memory_order_relaxed);
    }
    const auto tensors = make_sliced_tensors(inputs, slots);
    // Accounts the wall time and the bytes of this call, whichever path loads
    struct LoadTimer {
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        uint64_t bytes;
        ~LoadTimer() {
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->load_wall_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                                             std::memory_order_relaxed);
                perf->load_bytes.fetch_add(bytes, std::memory_order_relaxed);
            }
        }
    } load_timer{std::chrono::steady_clock::now(), 0};
    for (const auto& tensor : tensors) {
        if (!tensor.source) {
            load_timer.bytes += tensor.slice_size * expert_and_slot.size();
        }
    }
    if (auto* pack = moe_otd::PackFile::get(); pack && tensors.size() == moe_otd::PackLayer::kPieces && is_scale_streamed(0) && is_scale_streamed(1) &&
                                              is_scale_streamed(2) && std::none_of(tensors.begin(), tensors.end(), [](const auto& t) { return t.source != nullptr; })) {
        if (!_pack_checked) {
            _pack_checked = true;
            const auto weights_size = _weight_reader.file_size();
            _pack = pack->find(_weight_bin_offsets[0], weights_size);
            if (!_pack && pack->can_write()) {
                _pack = pack->write_layer(_weight_bin_offsets[0], weights_size, _config.num_expert, tensors, _weight_reader);
            }
        }
        if (_pack && _pack->num_expert == static_cast<size_t>(_config.num_expert) &&
            std::equal(tensors.begin(), tensors.end(), _pack->piece_size.begin(), [](const auto& t, size_t size) { return t.slice_size == size; })) {
            std::array<cldnn::memory::ptr, moe_otd::PackLayer::kPieces> pack_slots;
            for (size_t i = 0; i < pack_slots.size(); i++) {
                pack_slots[i] = tensors[i].slots;
            }
            // MOE_OTD_PACK_INTO_SLOT=1: one vectored O_DIRECT read per expert, straight into the host accessible slots (no device copies)
            static const bool into_slot = [] {
                const char* v = std::getenv("MOE_OTD_PACK_INTO_SLOT");
                return v && std::atoi(v) != 0;
            }();
            if (into_slot && moe_otd::slots_host_writable(pack_slots)) {
                moe_otd::fill_packed_batch_into_slots(pack->reader(), *_pack, pack_slots, expert_and_slot);
            } else {
                moe_otd::fill_packed_batch(stream, pack->reader(), *_pack, pack_slots, expert_and_slot);
            }
            return;
        }
    }
    moe_otd::fill_weights_memory_batch(stream, _weight_reader, tensors, expert_and_slot);
}

void OffloadExpertWeightProvider::configure_routed_views(const RoutedWeightViews& inputs, const RoutedWeightViews& slots) {
    reset_cache_if_slots_changed(slots);
    // The same slices as the synchronous loads (load_batch): a scale that is streamed (MOE_OTD_PACK / MOE_OTD_STREAM_SCALES) is a view of the weights file
    // that needs a transposition, and its resident constant is only the physical slot buffer, so it cannot be used as a source (the lookahead workers read
    // expert * slice_size out of it: wrong scales for the experts below the slot count, an out-of-bounds read above it)
    _load_tensors = make_sliced_tensors(inputs, slots);
}

std::shared_ptr<IExpertWeightProvider> OffloadExpertWeightProvider::clone() const {
    return std::make_shared<OffloadExpertWeightProvider>(_capacity, _config, _weight_bin_offsets, _weights_path);
}

std::optional<ExpertSlotLease> OffloadExpertWeightProvider::try_acquire_simultaneous(const std::vector<uint32_t>& experts,
                                                                                     const RoutedWeightViews& inputs,
                                                                                     const RoutedWeightViews& slot_buffers,
                                                                                     cldnn::stream& stream) {
    configure_routed_views(inputs, slot_buffers);
    // wall time of this whole call (lookup + loads), for the OTD_INFER breakdown
    struct AcquireTimer {
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~AcquireTimer() {
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->acquire_ns.fetch_add(
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                    std::memory_order_relaxed);
                perf->acquire_calls.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } acquire_timer;

    // Deduplicate to check capacity
    std::unordered_map<uint32_t, size_t> expert_to_slot;
    expert_to_slot.reserve(experts.size());

    std::vector<size_t> slots(experts.size());
    auto* perf = moe_otd::get_perf_counters();

    // The lookups of this call, for MOE_OTD_TRACE_FILE
    std::vector<std::pair<uint32_t, bool>> traced;
    const bool tracing = moe_otd::expert_trace_enabled();
    // The misses of this call are loaded together, so that their file reads overlap
    std::vector<std::pair<size_t, size_t>> pending;
    auto flush_pending = [&]() {
        load_batch(pending, inputs, slot_buffers, stream);
        for (const auto& expert_and_slot : pending) {
            _cache->set_filled(expert_and_slot.second);
        }
        pending.clear();
    };

    for (size_t i = 0; i < experts.size(); i++) {
        const uint32_t expert = experts[i];
        auto it = expert_to_slot.find(expert);
        if (it != expert_to_slot.end()) {
            slots[i] = it->second;
            continue;
        }

        // Check if we would exceed capacity
        if (expert_to_slot.size() >= _capacity) {
            // Do not read the misses collected so far: the caller falls back to acquire_one per expert in expert id order, and
            // that walk evicts most of this pre-pass set (first-seen order) before it reaches it, so those reads were wasted
            // (~80% of them in a 1K token prefill). The entries stay in the cache marked as not filled, and acquire_one loads
            // them when it gets to them.
            // MOE_OTD_PREPASS_FLUSH=1 restores the old behaviour (read them anyway) for A/B measurements.
            static const bool flush_prepass = [] {
                const char* v = std::getenv("MOE_OTD_PREPASS_FLUSH");
                return v && std::atoi(v) != 0;
            }();
            if (flush_prepass) {
                flush_pending();
            } else {
                pending.clear();
            }
            if (tracing) {
                moe_otd::trace_expert_lookup(this, true, traced);
            }
            return std::nullopt;
        }

        const auto item = _cache->get_lru_item(expert);
        const auto slot = item.first;

        if (tracing) {
            traced.emplace_back(expert, !item.second);
        }
        if (item.second) {
            if (perf) {
                perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            if (perf) {
                perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
            }
            pending.emplace_back(expert, slot);
        }

        expert_to_slot.emplace(expert, slot);
        slots[i] = slot;
    }

    flush_pending();
    if (tracing) {
        moe_otd::trace_expert_lookup(this, true, traced);
    }
    return slots;
}

std::optional<IExpertWeightProvider::DeferredLease> OffloadExpertWeightProvider::acquire_deferred(const std::vector<uint32_t>& experts,
                                                                                                   const RoutedWeightViews& inputs,
                                                                                                   const RoutedWeightViews& slot_buffers,
                                                                                                   cldnn::stream& stream) {
    configure_routed_views(inputs, slot_buffers);
    std::unordered_map<uint32_t, size_t> expert_to_slot;
    expert_to_slot.reserve(experts.size());
    DeferredLease lease;
    lease.slots.resize(experts.size());
    auto* perf = moe_otd::get_perf_counters();
    std::vector<std::pair<uint32_t, bool>> traced;
    const bool tracing = moe_otd::expert_trace_enabled();
    for (size_t i = 0; i < experts.size(); i++) {
        const uint32_t expert = experts[i];
        const auto it = expert_to_slot.find(expert);
        if (it != expert_to_slot.end()) {
            lease.slots[i] = it->second;
            continue;
        }
        if (expert_to_slot.size() >= _capacity) {
            complete_deferred(lease.pending, inputs, slot_buffers, stream);
            if (tracing) {
                moe_otd::trace_expert_lookup(this, true, traced);
            }
            return std::nullopt;
        }
        const auto item = _cache->get_lru_item(expert);
        const auto slot = item.first;
        if (tracing) {
            traced.emplace_back(expert, !item.second);
        }
        if (item.second) {
            if (perf) {
                perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            if (perf) {
                perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
            }
            lease.pending.emplace_back(expert, slot);
        }
        expert_to_slot.emplace(expert, slot);
        lease.slots[i] = slot;
    }
    if (tracing) {
        moe_otd::trace_expert_lookup(this, true, traced);
    }
    return lease;
}

void OffloadExpertWeightProvider::complete_deferred(const std::vector<std::pair<size_t, size_t>>& pending,
                                                    const RoutedWeightViews& inputs,
                                                    const RoutedWeightViews& slot_buffers,
                                                    cldnn::stream& stream) {
    if (pending.empty()) {
        return;
    }
    load_batch(pending, inputs, slot_buffers, stream);
    for (const auto& expert_and_slot : pending) {
        _cache->set_filled(expert_and_slot.second);
    }
}

size_t OffloadExpertWeightProvider::acquire_one(uint32_t expert, const RoutedWeightViews& inputs, const RoutedWeightViews& slots, cldnn::stream& stream) {
    configure_routed_views(inputs, slots);
    auto* perf = moe_otd::get_perf_counters();

    const auto item = _cache->get_lru_item(expert);
    const auto slot = item.first;
    if (moe_otd::expert_trace_enabled()) {
        moe_otd::trace_expert_lookup(this, false, {{expert, !item.second}});
    }

    if (item.second) {
        if (perf) {
            perf->gpu_hits.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (perf) {
            perf->gpu_misses.fetch_add(1, std::memory_order_relaxed);
        }
        load(expert, slot, inputs, slots, stream);
        _cache->set_filled(slot);
    }

    return slot;
}

}  // namespace ov::intel_gpu::ocl::moe
