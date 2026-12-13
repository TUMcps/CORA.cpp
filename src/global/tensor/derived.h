// derived - the portable defaults of the derived and fused Tensor operations
//
// Also the checks of the front end that they share.
//
// Each default is made of core operations only, so it runs on any backend and, on lean, rounds in
// the order of those operations. A backend that overrides one natively must agree with it (ops.def,
// tests/global/tensor/test_tensor_overrides.cpp calls both).
//
// Syntax:
//           Tensor E = derived::expm(A);
//           detail::check_pair(a, b);
//
// See also: tensor.h, derived.cpp, fused.cpp

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstdint>
#include <source_location>
#include <utility>
#include <vector>

namespace cora {

namespace detail {

/// An error unless a and b share backend, device and dtype; it says which is where.
void check_pair(const Tensor &a, const Tensor &b,
                const std::source_location &where = std::source_location::current());

/// The axis (negative counts from the end) of a tensor of `rank` axes, checked.
int axis_of(int axis, int64_t rank,
            const std::source_location &where = std::source_location::current());

/// t as it may enter the not_differentiable `op`: detached, with a warning once per op (an error
/// under GradientsScope) named after the operation at `where`, when it needs gradients; else t.
Tensor without_gradient(TensorOp op, const Tensor &t,
                        const std::source_location &where = std::source_location::current());

/// Sets the thread pools of the compiled-in backends (libtorch) to `n`.
void set_backend_threads(int n);

} // namespace detail

namespace derived {

// Derived operations with a virtual hook (a backend may override them)
Tensor expm(const Tensor &A);
Tensor sort(const Tensor &x, int axis, bool descending);
std::pair<Tensor, Tensor> topk(const Tensor &x, int64_t k, int axis, bool largest);
Tensor kron(const Tensor &A, const Tensor &B);
Tensor matrix_norm(const Tensor &A, Tensor::Norm ord);
Tensor vector_norm(const Tensor &x, Tensor::Norm ord, int axis, bool keepdims);
Tensor diag(const Tensor &v);
Tensor conv2d(const Tensor &x, const Tensor &kernel, const Tensor::ConvSpec &spec);
Tensor conv_transpose2d(const Tensor &y, const Tensor &kernel, const std::array<int64_t, 2> &size,
                        const Tensor::ConvSpec &spec);

/// The index lists of a convolution of an input of H x W pixels with a kh x kw kernel: per
/// (offset, output pixel), offset-major, its input pixel (`patch`; padding: H W), and per input
/// pixel its `fold` patch entries (`col2im`; none: Ho Wo kh kw), which the transpose sums.
struct ConvLists {
    int64_t Ho = 0, Wo = 0, fold = 1;
    std::vector<int64_t> patch, col2im;
};
ConvLists conv_lists(int64_t H, int64_t W, int64_t kh, int64_t kw, const Tensor::ConvSpec &spec);

// Fused primitives
std::pair<Tensor, Tensor> zonotope_linear_map(const Tensor &M, const Tensor &c, const Tensor &G);
std::pair<Tensor, Tensor> zonotope_interval_map(const Tensor &inf, const Tensor &sup,
                                                const Tensor &c, const Tensor &G);
std::pair<Tensor, Tensor> zonotope_linear_combination(const Tensor &c1, const Tensor &G1,
                                                      const Tensor &c2, const Tensor &G2);
std::pair<Tensor, Tensor> interval_matmul(const Tensor &inf, const Tensor &sup, const Tensor &M);
std::pair<Tensor, Tensor> matmul_interval(const Tensor &M, const Tensor &inf, const Tensor &sup);
std::pair<Tensor, Tensor> girard_split(const Tensor &G, int64_t keep);
Tensor abs_sum(const Tensor &x);
Tensor abs_sum_rows(const Tensor &x);

} // namespace derived

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
