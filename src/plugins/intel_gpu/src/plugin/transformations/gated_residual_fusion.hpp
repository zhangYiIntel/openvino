// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/core/node.hpp"
#include "openvino/op/gated_residual.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// @brief Whether the GPU kernels run a READ with floating-point weights (the form ov::pass::GatedResidualReadFusion
/// produces): f16 everywhere, the supported branch count and geometry.
/// @param systolic the device runs the dpas READ kernels, which lifts the geometry limits of the scalar kernel.
bool is_gated_residual_read_supported(const std::shared_ptr<const ov::Node>& node, bool systolic);

/// @brief Whether the GPU kernels run a READ with compressed weights (the form ov::pass::ConvertGatedResidualToCompressed
/// produces): f16 per-group scales, the supported group sizes and matrix shapes.
bool is_gated_residual_compressed_read_supported(const std::shared_ptr<const ov::op::internal::GatedResidual>& gr);

/// @brief Lowers the common ov::op::internal::GatedResidual (READ, WRITE) to ov::intel_gpu::op::GatedResidual.
///
/// The READ fusion is device-agnostic (ov::pass::GatedResidualReadFusion): the GPU limits (f16, branch count, geometry,
/// compressed forms) are applied by the callbacks the GPU pipeline sets on it and on
/// ov::pass::ConvertGatedResidualToCompressed, so every operation reaching this pass has an implementation.
/// The scales / zero points of compressed weights are [N, G] in the common operation; this pass transposes them to the
/// [G, N] layout the kernels read and sets `scale_gn` on the GPU operation.
class ConvertGatedResidualToGPUInternal : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertGatedResidualToGPUInternal");
    ConvertGatedResidualToGPUInternal();
};

/// @brief Recognizes the Gated Residual WRITE / COMBINE pattern.
///
/// Canonical sub-graph:
///   inj  = MatMul(rbar, W_inject, transpose_b)  // W_inject: [C, C*D]
///   S    = 2 * Sigmoid(inj * 1/C)               // per-branch scalar gate in (0, 2)
///   R'   = Reshape(Reshape(R, [T,C,D]) + Reshape(S,[T,C,1]) * Reshape(Y,[T,1,D]), [T, C*D])
///
/// The gate `S` is consumed as an opaque [*, C] input; the `2 * Sigmoid(...)` that produces
/// it stays outside the fused op (unless the common READ fusion folded it into the READ op).
class GatedResidualWriteFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("GatedResidualWriteFusion");
    GatedResidualWriteFusion();
};

}  // namespace ov::intel_gpu
