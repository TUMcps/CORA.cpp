// norm - an upper bound on the norm of the points of a zonotope
//
// "ub" is the norm of the interval enclosure of the zonotope, so no point has a larger norm.
//
// Syntax:
//           val = Z.norm();
//           val = Z.norm(type);
//           val = Z.norm(type, method);
//
// Inputs:
//           Z - a zonotope of dimension n
//           type - which norm:
//             Tensor::Norm::one
//             Tensor::Norm::two (default)
//             Tensor::Norm::inf
//             Tensor::Norm::fro
//           method - how the bound is computed:
//             "ub" (default)   the norm of the interval enclosure of the zonotope
//             "exact"          Error::not_supported, it needs a mixed-integer solver
//             "ub_convex"      Error::not_supported, it needs a semidefinite solver
//
// Outputs:
//           val - the bound (...)
//
// See also: interval, minnorm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@zonotope/norm_.m
// CORA: contSet/@interval/norm_.m
// CORA: matrixSet/@matZonotope/norm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The p-norm of the largest magnitudes of the coordinates of the interval enclosure: the sum for
/// 1, the 2-norm for 2, the maximum else.
Tensor aux_norm_of_magnitudes(const Interval &box, Tensor::Norm type) {
    const Tensor largest = box.inf().abs().maximum(box.sup().abs());
    if (type == Tensor::Norm::one) {
        return largest.sum(-1);
    }
    if (type == Tensor::Norm::two) {
        return largest.square().sum(-1).sqrt();
    }
    return largest.max(-1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::norm_impl(Tensor::Norm type, const std::string &method) const {
    // 1. only the upper bound is computed
    if (method != "ub") {
        CORA_FAIL(Error::not_supported, "norm: the method '" + method + "' needs a " +
                                            (method == "exact" ? "mixed-integer" : "semidefinite") +
                                            " solver");
    }
    // 2. a matrix zonotope: the norm of its interval matrix, not the 2-norm
    if (elem_rank_ == 2) {
        if (type == Tensor::Norm::two) {
            CORA_FAIL(Error::wrong_value,
                      "norm: the 2-norm of a matrix zonotope is not supported, use 1 or Inf");
        }
        return interval_impl().norm(type);
    }
    // 3. the Frobenius norm of the interval enclosure
    if (type == Tensor::Norm::fro) {
        return interval_impl().norm(type);
    }
    // 4. the interval enclosure of the zonotope
    const Interval box = interval_impl();
    // 5. the norm of the largest magnitude of each coordinate
    return aux_norm_of_magnitudes(box, type);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
