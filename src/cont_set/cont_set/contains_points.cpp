// contains_points - whether a set contains points, one flag per point, for every set class
//
// The entry of ContSet that generic code calls: the class decides each point, up to tol, and the
// answer has one flag for every point, so that S.contains(p).all() asks for all of them. The
// tolerance is checked here (Error::wrong_value if negative), the shape of the points and the
// method by the class. A class without point containment raises Error::noops.
//
// Syntax:
//           mask = S.contains(p);
//           mask = S.contains(p, method);
//           mask = S.contains(p, method, tol);
//
// Inputs:
//           S - a set of dimension n
//           p - points (..., N, n), or one point (n)
//           method - how containment is decided, as the class lists it:
//             "exact" (default)   decided exactly
//             "approx"            as the class decides it: the same as "exact" or a sufficient test
//           tol - how far a point may lie outside; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//
// See also: contains, Interval::contains, Zonotope::contains

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/mask.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::contains are wrong: the class checks the points and the method.
void aux_check_inputs(const Tensor &p, const Tol &tol) { check_tol(tol, p.dtype(), "contains"); }

} // namespace


// ===========================================  MAIN  =========================================== //

Mask ContSet::contains(const Tensor &p, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, tol);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return contains_points_impl(p, method, tol);
}

Mask ContSet::contains_points_impl(const Tensor &, const std::string &, Tol) const {
    // 1. no point containment in this class
    priv_noops("contains", *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
