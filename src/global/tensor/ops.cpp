// ops - the table of Tensor operations (ops.def) and the gradient policy
//
// The table lists every operation with its kind (core, derived or fused), whether it has a gradient
// and how closely the backends agree on it. A not_differentiable operation given a tensor that
// needs gradients computes on the detached tensor and warns once per operation and process
// ("CORA:notDifferentiable"); under GradientsScope it raises Error::not_supported instead. A mask
// (a comparison, isnan, isinf, isfinite) is piecewise: it carries no gradient and never comes here.
//
// Syntax:
//           rows = tensor_ops();
//           row = op_info(op);
//           GradientsScope scope();
//           GradientsScope scope(strict);
//
// Inputs:
//           op - the operation, one of TensorOp
//           strict - whether a not_differentiable operation on a tensor that needs gradients raises
//             instead of warning; default true; the mode holds on this thread until the scope ends
//
// Outputs:
//           rows - the rows of ops.def, in the order of TensorOp
//           row - the row of the operation: name, kind, gradient, agreement, its factor k and
//             summary
//
// See also: ops.def, tensor.h, docs/tensor.md

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the Tensor operation table replaces MATLAB's matrices.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <atomic>
#include <cstddef>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of ops.def, in their order (the order of TensorOp).
const std::vector<OpInfo> &aux_table() {
    static const std::vector<OpInfo> table = {
#define CORA_TENSOR_OP(name, kind, gradient, agreement, k, summary)                                \
    {#name, OpKind::kind, Gradient::gradient, Agreement::agreement, k, summary},
#include "cora/global/tensor/ops.def"
#undef CORA_TENSOR_OP
    };
    return table;
}

/// Whether the warning of each operation was given.
std::atomic<bool> aux_warned[kOpCount];

thread_local bool aux_strict = false;

} // namespace


// ===========================================  MAIN  =========================================== //

const std::vector<OpInfo> &tensor_ops() {
    // 1. the rows of ops.def
    return aux_table();
}

const OpInfo &op_info(TensorOp op) {
    // 1. the row of the operation
    return aux_table()[static_cast<std::size_t>(op)];
}

GradientsScope::GradientsScope(bool strict) : previous_(aux_strict) {
    // 1. the scope's mode, restored when it ends
    aux_strict = strict;
}

GradientsScope::~GradientsScope() {
    // 1. the mode before the scope
    aux_strict = previous_;
}

// One warning per operation and process; strict, an error.
Tensor detail::without_gradient(TensorOp op, const Tensor &t) {
    // 1. a tensor without gradient passes
    if (!t.requires_grad()) {
        return t;
    }
    // 2. the row of the operation
    const OpInfo &info = op_info(op);
    // 3. what to say about it
    const std::string message = std::string("CoraTensor::") + info.name +
                                " is not differentiable: its result carries no gradient";
    // 4. strict mode fails
    if (aux_strict) {
        CORA_FAIL(Error::not_supported, message + " (strict_gradients is on)");
    }
    // 5. else it warns once
    if (!aux_warned[static_cast<std::size_t>(op)].exchange(true)) {
        warn("CORA:notDifferentiable", message);
    }
    // 6. the tensor without gradient
    return t.detach();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
