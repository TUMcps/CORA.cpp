// contains - whether a set contains points, or the first of two sets contains the second
//
// For points, the entry of ContSet that generic code calls: the class decides each point up to
// tol, and the answer has one flag per point, so that S.contains(p).all() asks for all of them. The
// tolerance is checked here (Error::wrong_value if negative), the shape of the points and the
// method by the class; a class without point containment raises Error::noops.
// For two sets, the table of binary_pairs() holds the pairs: a zonotope, a polytope, a constrained
// zonotope, a bundle, a capsule and an ellipsoid each contain sets of a few classes, the empty set
// contains only an empty one and the whole space contains every set (see the contains of the
// class). A pair that is not in the table raises Error::noops, a negative tol Error::wrong_value
// and sets of different dimension Error::dimension_mismatch. For a batch, every member must
// contain.
//
//           res = (S2 is a subset of S1 enlarged by tol)
//
// Syntax:
//           mask = S.contains(p);
//           mask = S.contains(p, method);
//           mask = S.contains(p, method, tol);
//           res = contains(S1, S2);
//           res = contains(S1, S2, tol);
//
// Inputs:
//           S - a set of dimension n
//           p - points (..., N, n), or one point (n)
//           method - how containment of points is decided, as the class lists it (optional):
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact", or a sufficient test, as the class says
//           S1 - the containing set, of dimension n
//           S2 - the set that may lie inside, of dimension n
//           tol - how far a point or S2 may lie outside, as the class relaxes it; optional,
//             default: the repository tolerance
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - true if S2 lies inside S1 up to tol; one bool for a batch (shape ())
//
// See also: registry, is_intersecting, Interval::contains, Zonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/registry.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of contains are wrong.
void aux_check_inputs(const ContSet &S1, const ContSet &S2, const std::optional<double> &tol) {
    detail::check_operands(BinaryOp::contains, S1, S2, tol);
}

/// Raises if the inputs of ContSet::contains are wrong: the class checks the points and the method.
void aux_check_inputs(const Tensor &p, const Tol &tol) { check_tol(tol, p.dtype(), "contains"); }

} // namespace


// ===========================================  MAIN  =========================================== //

bool contains(const ContSet &S1, const ContSet &S2, Tol tol) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S1, S2, tol);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. dispatch to the classes of the sets
    return detail::contains_impl(S1, S2, tol);
}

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
