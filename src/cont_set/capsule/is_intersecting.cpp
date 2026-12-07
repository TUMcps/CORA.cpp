// is_intersecting - whether a capsule meets points or a capsule
//
// Two capsules meet if the least distance of their segments is at most the sum of the radii, up to
// tol. The distance is exact, in closed form for two segments (docs/cora-differences.md). A point
// meets the capsule if it lies inside. The empty capsule meets nothing. Of a batch, every member
// must meet.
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
//           C - a capsule of dimension n
//           p - points (..., N, n), or one point (n)
//           S - a capsule of dimension n
//           method - how the intersection is decided:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the capsule has one algorithm
//           tol - slack on the sum of the radii; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - whether the capsules meet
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
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/mask.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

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
    // 2. a point meets the capsule if it lies inside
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
