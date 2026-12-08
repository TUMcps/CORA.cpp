// ellipsoid_gradients - what the torch tests of the ellipsoid share: inputs and outputs of a check
//
// Syntax:
//           gradcheck("interval",
//                     [](const Inputs &x) { return parts(ellipsoid_of(x).interval()); },
//                     random_ellipsoid_factors(3));
//
// Sets:
//           two inputs (L, q) per set, with Q = L L' + I/2 symmetric by construction; parts are the
//           outputs of a result
//
// See also: cont_set/zonotope/zonotope_gradients.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/zonotope_gradients.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace test {

/// The shape matrix and center of an ellipsoid, as the outputs of a function.
inline Inputs parts(const cora::sets::Ellipsoid &E) { return {E.Q(), E.q()}; }

/// The ellipsoid of the factor L (n, n) and the center q (n) from `first` on.
inline cora::sets::Ellipsoid ellipsoid_of(const Inputs &x, std::size_t first = 0) {
    const cora::Tensor &L = x[first];
    const cora::Tensor LL = L.matmul(L.matrix_transpose());
    const cora::Tensor Q = (LL + LL.matrix_transpose()) * 0.5 + L.eye_like(L.shape()[0]) * 0.5;
    return {x[first + 1], Q};
}

/// L (n, n) and q (n) away from zero.
inline std::vector<torch::Tensor> random_ellipsoid_factors(int64_t n) {
    const std::vector<torch::Tensor> zonotope = random_zonotope(n, n);
    return {zonotope[1], zonotope[0].squeeze(-1)};
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
