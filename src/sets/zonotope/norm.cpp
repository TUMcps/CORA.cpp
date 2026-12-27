// norm - an upper bound on the norm of the points of a zonotope
//
// "ub" is the norm of the interval enclosure of the zonotope and "ub_convex" a bound at most
// sqrt(pi / 2) times the largest norm, so no point has a larger norm.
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
//             "exact"          the largest norm of a vertex, 2-norm only, at most 24 generators
//             "ub_convex"      by a semidefinite program (priv_norm_ub), 2-norm only, not a batch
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
// CORA: contSet/@zonotope/private/priv_norm_exact.m
// CORA: contSet/@zonotope/private/priv_norm_ub.m
// CORA: contSet/@interval/norm_.m
// CORA: matrixSet/@matZonotope/norm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstdint>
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


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::norm_maximizer are wrong.
void aux_check_maximizer(Tensor::Norm type, const Tensor &c, int64_t elem_rank) {
    if (!(type == Tensor::Norm::two)) {
        CORA_FAIL(Error::not_supported, std::string("only the Euclidean norm is supported"));
    }
    if (!(elem_rank == 1 && c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("only a single vector zonotope is supported"));
    }
}

/// The norm of the interval enclosure `box` of a vector zonotope (the norm of the largest
/// magnitudes of its coordinates) or of a matrix zonotope (the norm of its interval matrix, not the
/// 2-norm).
Tensor aux_bound(const Interval &box, Tensor::Norm type, int64_t elem_rank) {
    if (elem_rank == 2 && type == Tensor::Norm::two) {
        CORA_FAIL(Error::wrong_value,
                  "the 2-norm of a matrix zonotope is not supported, use 1 or Inf");
    }
    return elem_rank == 2 || type == Tensor::Norm::fro ? box.norm(type)
                                                       : aux_norm_of_magnitudes(box, type);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::norm_impl(Tensor::Norm type, const std::string &method) const {
    // 1. the exact norm: the largest norm of a vertex
    if (method == "exact") {
        return norm_maximizer(type).vector_norm(Tensor::Norm::two, -1);
    }
    // 2. the convex bound, the center as one more generator
    if (method == "ub_convex") {
        aux_check_maximizer(type, c_, elem_rank_);
        const Tensor all = Tensor::concat({c_.reshape({1, c_.size(-1)}), G_}, 0);
        return Tensor::like(c_, {priv_norm_ub(all)}, {});
    }
    // 3. the upper bound: the norm of the interval enclosure
    return aux_bound(interval_impl(), type, elem_rank_);
}

Tensor Zonotope::norm_maximizer(Tensor::Norm type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_maximizer(type, c_, elem_rank_);
    }

    // 1. the vertex of largest Euclidean norm
    return priv_norm_exact(c_, G_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
