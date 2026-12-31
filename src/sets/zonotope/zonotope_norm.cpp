// zonotope_norm - the norm of a point with the zonotope, centered at the origin, as unit ball
//
// The norm is a linear program; the center of Z is ignored. Where the programs are checked the
// value is the largest double proved to be at most the norm. With a center other than the origin
// beta is not a valid minimizer and a warning says so. Not a batch.
//
// Syntax:
//           s = Z.zonotope_norm(p);
//           [s, beta] = Z.zonotope_norm_minimizer(p);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           p - a point (n)
//
// Outputs:
//           s - the least s with G beta = p and |beta|_inf <= s, infinite if p is outside the span
//             ()
//           beta - the minimizer (m); empty (0) if s is infinite
//
// See also: contains, minnorm
//
// References:
//    [1] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@zonotope/zonotopeNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the call is refused: a batch, or a point that is not a column of the dimension.
void aux_check_inputs(const Zonotope &Z, const Tensor &p) {
    if (Z.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  (std::string("a linear program per zonotope: it supports a single "
                               "zonotope, not a batch")));
    }
    if (p.shape() != Shape{Z.dim()}) {
        CORA_FAIL(Error::dimension_mismatch,
                  ("the point must be a vector (" + std::to_string(Z.dim()) + "), got the shape " +
                   shape_text(p.shape())));
    }
}

/// The norm and the minimizer on the host.
ZonotopeNorm aux_solve(const Zonotope &Z, const Tensor &p) {
    return priv_zonotope_norm_minimizer(priv_host_zonotope(Z), p.data(), linprog_checked());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::zonotope_norm(const Tensor &point) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(point));
    }

    // 1. a point with the axes of the elements
    const Tensor p = broadcast_operand(point);

    // 2. norm: the optimum of the program
    return Tensor::like(G_, {aux_solve(*this, p).value}, {});
}

std::pair<Tensor, Tensor> Zonotope::zonotope_norm_minimizer(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the optimum of the program
    const ZonotopeNorm solution = aux_solve(*this, p);
    // 2. tolerance
    const double tol = resolve_tol(Tol{}, c_.dtype());
    // 3. the norm is for a zero-centered zonotope
    if (within_tol(c_.expand_dims(-1), c_.expand_dims(-1).zeros_like(), tol)
            .all(-2)
            .all(-1)
            .item() == 0.0) {
        warn(Warning::unreliable, "the minimizer might not be valid as the "
                                  "zonotope is not zero-centered");
    }
    // 4. number of factors
    const int64_t m = int64_t(solution.minimizer.size());
    // 5. the norm and the minimizing factors
    return {Tensor::like(G_, {solution.value}, {}), Tensor::like(G_, solution.minimizer, {m})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
