// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gated_residual_fusion.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "intel_gpu/op/gated_residual.hpp"
#include "intel_gpu/primitives/gated_residual_caps.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_residual.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"

namespace ov::intel_gpu {

namespace {

namespace caps = cldnn::gated_residual_caps;

/// A [*, C, 1] view of the write gate with a static C. Matching-time predicate (not just a callback check) so that the
/// commutative Multiply binds the gate and Y views the right way round instead of accepting the first swapped binding.
bool is_gate_view(const ov::Output<ov::Node>& out) {
    const auto& ps = out.get_partial_shape();
    return ps.rank().is_static() && ps.size() >= 2 && ps[ps.size() - 1].is_static() && ps[ps.size() - 1].get_length() == 1 && ps[ps.size() - 2].is_static();
}

/// A [*, 1, D] view of the sub-layer output with a static D.
bool is_y_view(const ov::Output<ov::Node>& out) {
    const auto& ps = out.get_partial_shape();
    return ps.rank().is_static() && ps.size() >= 2 && ps[ps.size() - 2].is_static() && ps[ps.size() - 2].get_length() == 1 && ps[ps.size() - 1].is_static();
}

/// `ps` has the rank of `ref` and equal static or both dynamic leading dimensions. A static 1 against a dynamic dimension may be a
/// broadcast, which the row-wise WRITE kernel does not model.
bool has_same_leading_dims(const ov::PartialShape& ps, const ov::PartialShape& ref) {
    if (ps.rank().is_dynamic() || ref.rank().is_dynamic() || ps.size() != ref.size()) {
        return false;
    }
    for (size_t i = 0; i + 1 < ps.size(); ++i) {
        const bool both_static = ps[i].is_static() && ref[i].is_static();
        if (both_static ? ps[i] != ref[i] : (ps[i].is_static() || ref[i].is_static())) {
            return false;
        }
    }
    return true;
}

/// Reads the [..., C, D] branch split from a Reshape's inferred output shape, so rank-4
/// [B, L, C, D] splits and ShapeOf-built (non-Constant) targets of dynamic models qualify.
bool get_branch_split(const ov::Output<ov::Node>& split, size_t& C, size_t& D) {
    const auto& ps = split.get_partial_shape();
    if (ps.rank().is_dynamic() || ps.size() < 3 || ps[ps.size() - 2].is_dynamic() || ps[ps.size() - 1].is_dynamic()) {
        return false;
    }
    C = static_cast<size_t>(ps[ps.size() - 2].get_length());
    D = static_cast<size_t>(ps[ps.size() - 1].get_length());
    return true;
}

bool is_f16(const ov::Output<ov::Node>& out) {
    return out.get_element_type() == ov::element::f16;
}

/// [N, G] -> [G, N]; nullptr when `src` is not a rank-2 Constant.
std::shared_ptr<ov::op::v0::Constant> transpose_to_gn(const ov::Output<ov::Node>& src) {
    const auto c = ov::as_type_ptr<ov::op::v0::Constant>(src.get_node_shared_ptr());
    if (!c || c->get_shape().size() != 2) {
        return nullptr;
    }
    const size_t N = c->get_shape()[0];
    const size_t G = c->get_shape()[1];
    const auto et = c->get_element_type();
    if (et == ov::element::f16) {
        const auto ng = c->cast_vector<ov::float16>();
        std::vector<ov::float16> gn(ng.size());
        for (size_t n = 0; n < N; ++n) {
            for (size_t g = 0; g < G; ++g) {
                gn[(g * N) + n] = ng[(n * G) + g];
            }
        }
        return ov::op::v0::Constant::create(et, ov::Shape{G, N}, gn);
    }
    // 4 / 8-bit zero points of the weight type (4-bit ones are unpacked here and packed again by Constant::create)
    const auto ng = c->cast_vector<int32_t>();
    std::vector<int32_t> gn(ng.size());
    for (size_t n = 0; n < N; ++n) {
        for (size_t g = 0; g < G; ++g) {
            gn[(g * N) + n] = ng[(n * G) + g];
        }
    }
    return ov::op::v0::Constant::create(et, ov::Shape{G, N}, gn);
}

/// How the zero point of a compressed weight is stored, as far as the kernels are concerned.
enum class ZeroPoint {
    PerGroup,  ///< [N, G], like the scale: passed on as it is
    Zero,      ///< a single 0: the symmetric form of any weight type, no zero points
    Midpoint,  ///< a single 2^(bits - 1) on unsigned weights (older NNCF symmetric u4 / u8): the signed weights without zero points
};

/// Classifies the zero point `zp` of the weights of type `weights_type` whose scale is `scale`. Nothing for what the kernels cannot
/// run: not a Constant, or a single element of another value, or a shape that is neither the scale's nor a single element.
std::optional<ZeroPoint> classify_zero_point(const ov::Output<ov::Node>& zp, const ov::Output<ov::Node>& scale, const ov::element::Type& weights_type) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(zp.get_node_shared_ptr());
    if (!constant) {
        return std::nullopt;
    }
    if (zp.get_partial_shape() == scale.get_partial_shape()) {
        return ZeroPoint::PerGroup;
    }
    if (ov::shape_size(constant->get_shape()) != 1) {
        return std::nullopt;
    }
    const int32_t value = constant->cast_vector<int32_t>()[0];
    if (value == 0) {
        return ZeroPoint::Zero;
    }
    if (!weights_type.is_signed() && value == (1 << (weights_type.bitwidth() - 1))) {
        return ZeroPoint::Midpoint;
    }
    return std::nullopt;
}

/// q - 2^(bits - 1) is the sign-bit flip of every element, so unsigned weights with the midpoint zero point become the signed
/// weights without zero points by flipping that bit; the bytes of the weights keep everything else.
std::shared_ptr<ov::op::v0::Constant> flip_to_signed(const std::shared_ptr<ov::op::v0::Constant>& weights) {
    const size_t bits = weights->get_element_type().bitwidth();
    const auto* src = static_cast<const uint8_t*>(weights->get_data_ptr());
    std::vector<uint8_t> flipped(weights->get_byte_size());
    const uint8_t mask = bits == 4 ? 0x88 : 0x80;
    for (size_t i = 0; i < flipped.size(); ++i) {
        flipped[i] = src[i] ^ mask;
    }
    // No weightless cache attribute: the flipped bytes differ from the ones in the weights file.
    return std::make_shared<ov::op::v0::Constant>(bits == 4 ? ov::element::i4 : ov::element::i8, weights->get_shape(), flipped.data());
}

}  // namespace

// ===========================================================================
// Capabilities of the GPU kernels for the common GatedResidual
// ===========================================================================
bool is_gated_residual_read_supported(const std::shared_ptr<const ov::Node>& node, bool systolic) {
    const auto gr = ov::as_type_ptr<const ov::op::internal::GatedResidual>(node);
    OPENVINO_ASSERT(gr, "GatedResidual capabilities are asked about another operation: ", node->get_type_name());
    const auto& config = gr->get_config();
    const auto layout = gr->get_read_layout();
    if (config.mode != ov::op::internal::GatedResidual::Mode::READ || !layout || layout->compressed) {
        return false;
    }
    // The kernels are f16-only: another type would leave a node with no GPU implementation, turning a working decomposed
    // graph into a compile failure. The op takes the weights and the gain in the residual type.
    if (!is_f16(gr->input_value(layout->residual)) || !is_f16(gr->input_value(layout->norm_weight)) ||
        !is_f16(gr->input_value(layout->w_down)) || !is_f16(gr->input_value(layout->w_up)) ||
        (layout->write_gate && !is_f16(gr->input_value(layout->w_inject)))) {
        return false;
    }
    return caps::is_geometry_supported(op::GatedResidual::Mode::READ, config.hc_count, config.hidden_size, config.lowrank, systolic);
}

bool is_gated_residual_compressed_read_supported(const std::shared_ptr<const ov::op::internal::GatedResidual>& gr) {
    const auto layout = gr->get_read_layout();
    if (!layout || !layout->compressed) {
        return false;
    }
    const auto& config = gr->get_config();
    const size_t CD = config.hc_count * config.hidden_size;
    const size_t L = config.lowrank;

    // What the kernels get from one compressed weight: the weight type and whether it has zero points, after the lowering has
    // normalized the zero point (see ConvertGatedResidualToGPUInternal). All weights must end up in one form.
    struct Form {
        ov::element::Type type;
        bool has_zp;
        size_t groups;
        bool operator==(const Form& other) const {
            return type == other.type && has_zp == other.has_zp;
        }
    };
    // A scale is a f16 [N, G] Constant (a single-element one has no GPU form); the lowering transposes it to the kernel layout.
    auto inspect = [&](size_t weights_idx, size_t scale_idx, size_t zp_idx, size_t N) -> std::optional<Form> {
        const auto& scale_ps = gr->get_input_partial_shape(scale_idx);
        if (!is_f16(gr->input_value(scale_idx)) || scale_ps.is_dynamic() || scale_ps.size() != 2 || scale_ps[0] != static_cast<int64_t>(N) ||
            !ov::is_type<ov::op::v0::Constant>(gr->get_input_node_ptr(scale_idx))) {
            return std::nullopt;
        }
        Form form{gr->get_input_element_type(weights_idx), false, static_cast<size_t>(scale_ps[1].get_length())};
        if (layout->has_zp) {
            const auto zero_point = classify_zero_point(gr->input_value(zp_idx), gr->input_value(scale_idx), form.type);
            if (!zero_point) {
                return std::nullopt;
            }
            form.has_zp = *zero_point == ZeroPoint::PerGroup;
            if (*zero_point == ZeroPoint::Midpoint) {
                // The weights are rewritten, which needs their bytes.
                if (!ov::is_type<ov::op::v0::Constant>(gr->get_input_node_ptr(weights_idx))) {
                    return std::nullopt;
                }
                form.type = form.type == ov::element::u4 ? ov::element::i4 : ov::element::i8;
            }
        }
        return form;
    };

    const auto down = inspect(layout->w_down, layout->scale_down, layout->zp_down, L);
    const auto up = inspect(layout->w_up, layout->scale_up, layout->zp_up, CD);
    if (!down || !up || !(*down == *up) || !caps::is_matrix_compression_supported(down->type.bitwidth(), L, CD, down->groups) ||
        !caps::is_matrix_compression_supported(up->type.bitwidth(), CD, L, up->groups)) {
        return false;
    }
    if (layout->write_gate) {
        const auto inject = inspect(layout->w_inject, layout->scale_inject, layout->zp_inject, config.hc_count);
        return inject && *inject == *down && caps::is_row_compression_supported(inject->type.bitwidth(), CD, inject->groups);
    }
    return true;
}

// ===========================================================================
// GR WRITE / COMBINE
// ===========================================================================
GatedResidualWriteFusion::GatedResidualWriteFusion() {
    using namespace ov::pass;
    using namespace ov::pass::pattern;

    auto write_gate = any_input();  // S: [T, C], produced by 2 * sigmoid(W_inject * Rbar / C)
    // The gate broadcasts as [*, C, 1] and Y as [*, 1, D]; both wrappers are structurally identical (Reshape-or-Unsqueeze
    // of a generic input), so the shape predicates are what lets the commutative Multiply bind the operands the right way round.
    auto gate_3d = wrap_type<ov::op::v1::Reshape, ov::op::v0::Unsqueeze>({write_gate, any_input()}, is_gate_view);

    auto y_src = any_input();
    auto y_3d = wrap_type<ov::op::v1::Reshape, ov::op::v0::Unsqueeze>({y_src, any_input()}, is_y_view);

    auto scaled = wrap_type<ov::op::v1::Multiply>({gate_3d, y_3d});

    // Case A (canonical): Add happens in the split [*, C, D] domain and a single
    // trailing reshape flattens the result back to [*, C*D] (this is the root).
    auto residual_3d = wrap_type<ov::op::v1::Reshape>({any_input(), any_input()});
    auto updated_a = wrap_type<ov::op::v1::Add>({residual_3d, scaled});
    // The kernels are f16-only: fusing another type would leave a node with no GPU implementation.
    auto result_a = wrap_type<ov::op::v1::Reshape>({updated_a, any_input()}, type_matches(ov::element::f16));

    // Case B: `scaled` is flattened first and added directly to an already-flat
    // residual stream; any reshape back to split form happens *after* the Add and is
    // left untouched by this pass (the fused op's WRITE output is always flat).
    auto scaled_flat = wrap_type<ov::op::v1::Reshape>({scaled, any_input()});
    auto residual_flat = any_input();
    auto updated_b = wrap_type<ov::op::v1::Add>({residual_flat, scaled_flat}, type_matches(ov::element::f16));

    auto root_pattern = result_a | updated_b;

    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](ov::pass::pattern::Matcher& m) {
        const auto& pm = m.get_pattern_value_map();
        auto root = m.get_match_root();
        if (transformation_callback(root)) {
            return false;
        }

        // Branch geometry from how the gate [*, C, 1] and Y [*, 1, D] views broadcast; the view predicates proved their shapes.
        const auto& gate_ps = pm.at(gate_3d).get_partial_shape();
        const auto& y_ps = pm.at(y_3d).get_partial_shape();
        const auto C = static_cast<size_t>(gate_ps[gate_ps.size() - 2].get_length());
        const auto D = static_cast<size_t>(y_ps[y_ps.size() - 1].get_length());
        if (!caps::is_geometry_supported(op::GatedResidual::Mode::WRITE, C, D, 0, false)) {
            return false;
        }

        // The kernel reads Y as [*, D] and the gate as [*, C]; the 3D views above only
        // prove a broadcast, not that the sources are not themselves already split.
        const auto& y_src_ps = pm.at(y_src).get_partial_shape();
        const auto& gate_src_ps = pm.at(write_gate).get_partial_shape();
        if (y_src_ps.rank().is_dynamic() || gate_src_ps.rank().is_dynamic() || y_src_ps.size() < 1 || gate_src_ps.size() < 1 ||
            y_src_ps[y_src_ps.size() - 1] != static_cast<int64_t>(D) || gate_src_ps[gate_src_ps.size() - 1] != static_cast<int64_t>(C)) {
            return false;
        }

        ov::Output<ov::Node> residual_out;
        const ov::Output<ov::Node> y_out = pm.at(y_src);
        const ov::Output<ov::Node> gate_out = pm.at(write_gate);

        if (pm.count(result_a) != 0) {
            // Case A: residual_3d's own split additionally proves the geometry matches
            // the one derived from gate/y above.
            size_t split_c = 0;
            size_t split_d = 0;
            if (!get_branch_split(pm.at(residual_3d), split_c, split_d) || split_c != C || split_d != D) {
                return false;
            }
            residual_out = pm.at(residual_3d).get_node_shared_ptr()->input_value(0);
        } else if (pm.count(updated_b) != 0) {
            residual_out = pm.at(residual_flat);
        } else {
            return false;
        }

        // A residual without a static width (PagedAttention) is proven by Y and the gate here.
        const auto& residual_ps = residual_out.get_partial_shape();
        if (residual_ps.rank().is_dynamic() || !residual_ps[residual_ps.size() - 1].compatible(static_cast<int64_t>(C * D))) {
            return false;
        }

        // The kernel walks the residual's rows, so Y and the gate must share its leading dimensions.
        if (!has_same_leading_dims(y_src_ps, residual_ps) || !has_same_leading_dims(gate_src_ps, residual_ps)) {
            return false;
        }

        auto gr = std::make_shared<op::GatedResidual>(ov::OutputVector{residual_out, y_out, gate_out},
                                                      op::GatedResidual::Mode::WRITE,
                                                      C,
                                                      D,
                                                      /*lowrank=*/0,
                                                      /*epsilon=*/0.0F,
                                                      /*produce_write_gate=*/false);
        if (!gr->get_output_partial_shape(0).compatible(root->get_output_partial_shape(0))) {
            return false;
        }
        gr->set_friendly_name(root->get_friendly_name());

        ov::copy_runtime_info(m.get_matched_nodes(), gr);
        ov::replace_node(root, gr);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(root_pattern, "GatedResidualWriteFusion");
    this->register_matcher(matcher, callback);
}

// ===========================================================================
// Lowering of the common ov::op::internal::GatedResidual
// ===========================================================================
ConvertGatedResidualToGPUInternal::ConvertGatedResidualToGPUInternal() {
    using namespace ov::pass::pattern;
    using CoreGr = ov::op::internal::GatedResidual;

    // FINAL_MIX has no GPU implementation: it is left to fail loudly rather than be lowered to a different op.
    auto core_gr_m = wrap_type<CoreGr>([](const ov::Output<ov::Node>& output) {
        return ov::as_type_ptr<CoreGr>(output.get_node_shared_ptr())->get_config().mode != CoreGr::Mode::FINAL_MIX;
    });

    ov::matcher_pass_callback callback = [](Matcher& m) {
        const auto core_gr = ov::as_type_ptr<CoreGr>(m.get_match_root());
        OPENVINO_ASSERT(core_gr, "ConvertGatedResidualToGPUInternal: matched node is expected to be GatedResidual");
        const auto& config = core_gr->get_config();
        const auto layout = core_gr->get_read_layout();

        // The inputs, their order and the outputs are the same in both operations. The scales and zero points of compressed
        // weights are [N, G] in the common one; the GPU kernels read [G, N] (N contiguous: one sub-group block read gives
        // every lane the scale of its own output channel), so they are transposed here and the op is marked `scale_gn`.
        ov::OutputVector inputs = core_gr->input_values();
        ov::NodeVector new_consts;
        const bool transpose = config.mode == CoreGr::Mode::READ && layout && layout->compressed;
        if (transpose) {
            // The scalar zero points the kernels cannot read are normalized first (is_gated_residual_compressed_read_supported()
            // made sure every weight of the op agrees on them): zero points that are 0 or the midpoint of unsigned weights
            // are dropped, the latter by moving to the signed weights. All or nothing, like the zero points themselves.
            struct Weight {
                size_t weights, scale, zp;
            };
            std::vector<Weight> weights{{layout->w_down, layout->scale_down, layout->zp_down}, {layout->w_up, layout->scale_up, layout->zp_up}};
            if (layout->write_gate) {
                weights.push_back({layout->w_inject, layout->scale_inject, layout->zp_inject});
            }
            bool keep_zp = layout->has_zp;
            for (const auto& w : weights) {
                const auto zero_point = layout->has_zp ? classify_zero_point(inputs[w.zp], inputs[w.scale], inputs[w.weights].get_element_type()) : std::nullopt;
                if (zero_point && *zero_point != ZeroPoint::PerGroup) {
                    keep_zp = false;
                }
                if (zero_point == ZeroPoint::Midpoint) {
                    const auto flipped = flip_to_signed(ov::as_type_ptr<ov::op::v0::Constant>(inputs[w.weights].get_node_shared_ptr()));
                    inputs[w.weights] = flipped->output(0);
                    new_consts.push_back(flipped);
                }
            }

            // residual, gain, W_down, W_up, scales [, zero points] [, W_inject, its scale [, its zero point]]
            ov::OutputVector lowered(inputs.begin(), inputs.begin() + 2);
            for (const auto& w : weights) {
                if (w.weights != layout->w_inject) {
                    lowered.push_back(inputs[w.weights]);
                }
            }
            auto push_transposed = [&](const ov::Output<ov::Node>& source) {
                // Rank-2 Constants are the condition of is_gated_residual_compressed_read_supported().
                const auto transposed = transpose_to_gn(source);
                OPENVINO_ASSERT(transposed, "ConvertGatedResidualToGPUInternal: scales and zero points are expected to be rank-2 Constants");
                lowered.push_back(transposed->output(0));
                new_consts.push_back(transposed);
            };
            push_transposed(inputs[layout->scale_down]);
            push_transposed(inputs[layout->scale_up]);
            if (keep_zp) {
                push_transposed(inputs[layout->zp_down]);
                push_transposed(inputs[layout->zp_up]);
            }
            if (layout->write_gate) {
                lowered.push_back(inputs[layout->w_inject]);
                push_transposed(inputs[layout->scale_inject]);
                if (keep_zp) {
                    push_transposed(inputs[layout->zp_inject]);
                }
            }
            inputs = std::move(lowered);
        }

        const auto gpu_gr = std::make_shared<op::GatedResidual>(
            inputs,
            config.mode == CoreGr::Mode::READ ? op::GatedResidual::Mode::READ : op::GatedResidual::Mode::WRITE,
            config.hc_count,
            config.hidden_size,
            config.lowrank,
            config.epsilon,
            config.produce_write_gate,
            /*scale_gn=*/transpose);
        gpu_gr->set_friendly_name(core_gr->get_friendly_name());
        new_consts.push_back(gpu_gr);
        ov::copy_runtime_info(core_gr, new_consts);
        ov::replace_node(core_gr, gpu_gr);
        return true;
    };

    register_matcher(std::make_shared<Matcher>(core_gr_m, "ConvertGatedResidualToGPUInternal"), callback);
}

}  // namespace ov::intel_gpu
