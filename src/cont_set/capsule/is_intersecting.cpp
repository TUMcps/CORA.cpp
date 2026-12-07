// is_intersecting - whether a capsule meets points or a capsule
//
// The distance is exact (a closed form for two segments); CORA's quadratic program has a Hessian
// a quarter of the right one, which pushes the minimizer to the box and misses intersections
// (docs/cora-differences.md). An empty capsule meets nothing. Of a batch: every member.
//
// Syntax:
//           mask = C.is_intersecting(p);
//           mask = C.is_intersecting(p, tol);
//           mask = C.is_intersecting(p, method);
//           mask = C.is_intersecting(p, method, tol);
//           res = C.is_intersecting(S);
//           res = C.is_intersecting(S, tol);
//           res = C.is_intersecting(S, method);
//           res = C.is_intersecting(S, method, tol);
//
// Inputs:
//           S - capsule of the dimension of C
//           p - points (..., N, n), or one point (n)
//           tol - slack on the sum of the radii; default: the repository tolerance
//           method - a string
//
// Outputs:
//           res - true if the axes' distance is at most r + S.r
//           mask - for points, which of them are in C
//
// See also: contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::is_intersecting are wrong.
void aux_check_inputs(const Capsule &self, const Tol &tol_arg, const Tensor &cc, const Tensor &p) {
    check_tol(tol_arg, cc.dtype(), "is_intersecting");
    priv_check_points(self, p, "is_intersecting");
}

/// Raises if the inputs of Capsule::is_intersecting are wrong.
void aux_check_inputs(const Capsule &self, const Tol &tol_arg, const Tensor &cc, const Capsule &S) {
    check_tol(tol_arg, cc.dtype(), "is_intersecting");
    priv_check_capsules(self, S, "is_intersecting");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Capsule::is_intersecting(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, cc(), p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. the points of the numeric case are CORA's call of contains
    return contains(p, tol);
}

bool Capsule::is_intersecting(const Capsule &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, cc(), S);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. distance of the two axes
    const Tensor distance = priv_segment_distance(cc(), gc(), S.cc(), S.gc());
    // 3. the axes are within the radii
    const Tensor meet = priv_at_most(distance, rc().add(S.rc()), tol);
    // 4. neither capsule is empty
    const Tensor present = (1.0 - priv_empty_mask(*this)).multiply(1.0 - priv_empty_mask(S));
    // 5. intersecting
    return priv_all(present.multiply(meet));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
