// plus - the sum of a probabilistic zonotope with another one, a zonotope or a point
//
// Two probabilistic zonotopes add their means as zonotopes (the centers add, the generators are
// joined) and their covariances as matrices: Sigma1 + Sigma2 [1, Eq. 4], the covariance of the sum
// of two independent Gaussians. A zonotope adds to the means only, a point translates them.
//
// Syntax:
//           R = P.plus(P2);
//           R = P.plus(Z);
//           R = P.plus(v);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           P2 - a probabilistic zonotope of dimension n
//           Z - a zonotope of dimension n, not a batch
//           v - a point (n)
//
// Outputs:
//           R - the sum
//
// Guarantee: exact
//
// See also: linear_map, operators
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the summand of dimension `n2` (of shape `shape`) matches the dimension n.
void aux_check_inputs(int64_t n, int64_t n2, const std::vector<int64_t> &shape) {
    if (!(shape.size() == 1 && n2 == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the summand must have the dimension " + std::to_string(n) +
                      " and no batch, got the shape " + shape_text(shape));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::plus(const ProbZonotope &P2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), P2.dim(), P2.center().shape());
    }

    // 1. result: the means add as zonotopes, the covariances as matrices
    return {Unchecked{}, Z_.plus(P2.Z_), Sigma_ + P2.Sigma_, gamma_};
}

ProbZonotope ProbZonotope::plus(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), Z2.elem_rank() == 1 ? Z2.dim() : -1, Z2.center().shape());
    }

    // 1. result: the zonotope adds to the means
    return {Unchecked{}, Z_.plus(Z2), Sigma_, gamma_};
}

ProbZonotope ProbZonotope::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), v.ndim() == 1 ? v.size(0) : -1, v.shape());
    }

    // 1. result: the means translated
    return {Unchecked{}, Z_.plus(v), Sigma_, gamma_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
