// boundary_point - the point where a ray from inside a set leaves it
//
// The ray runs from a point of the set (default: its center) in a direction dir. A zero direction,
// a dimension that differs from the set's, a start point that is NaN (the center of an unbounded
// set) or not in the set raise Error::wrong_value or Error::dimension_mismatch; the empty set has
// no point, (n, 0). Error::noops for a class without it.
//
// Syntax:
//           x = S.boundary_point(dir);
//           x = S.boundary_point(dir, start);
//
// Inputs:
//           S - a set
//           dir - the direction (n), not zero
//           start - the start of the ray, a point of S (n); optional, default: the center
//
// Outputs:
//           x - the point (n) on the boundary of S
//
// See also: Interval::boundary_point, Zonotope::boundary_point

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/boundaryPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/cont_set/private/priv_noops.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the direction is no nonzero vector of the dimension n.
void aux_check_direction(const Tensor &dir, int64_t n) {
    if (!(dir.shape() == Shape{n})) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the direction must be a vector of the dimension " + std::to_string(n));
    }
    bool zero = true;
    for (const double v : dir.data()) {
        zero = zero && std::abs(v) <= machine_eps();
    }
    if (zero) {
        CORA_FAIL(Error::wrong_value, "the direction must be nonzero");
    }
}

/// Raises if the start point is NaN (the center of an unbounded set) or of another dimension.
void aux_check_start(const Tensor &from, int64_t n) {
    for (const double v : from.data()) {
        if (std::isnan(v)) {
            CORA_FAIL(Error::wrong_value, "for unbounded sets, a start point must be provided");
        }
    }
    if (!(from.shape() == Shape{n})) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the start point must be a vector of the dimension " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::boundary_point(const Tensor &dir, const std::optional<Tensor> &start) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_direction(dir, dim());
    }

    // 1. the start of the ray: the center unless given
    const Tensor from = start ? *start : center();
    // 2. the start is a point of the dimension of the set, not NaN
    aux_check_start(from, dim());
    // 3. the empty set has no boundary point
    if (representsa_impl("emptySet", Tol{0.0})) {
        return from.zeros_like({dim(), 0});
    }
    // 4. the start lies in the set
    if (!contains(from).all()) {
        CORA_FAIL(Error::wrong_value, "the start point must be contained in the set");
    }

    // 5. the class checks the rest
    checks.hand_over();

    // 6. the class operation
    return boundary_point_impl(dir, from);
}

Tensor ContSet::boundary_point_impl(const Tensor &, const Tensor &) const {
    // 1. no operation
    priv_noops("boundary_point", *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
