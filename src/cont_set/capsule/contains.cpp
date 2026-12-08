// contains - whether a capsule contains points, a capsule, a zonotope or a box
//
// A point is inside if its distance to the segment c - g to c + g is at most r. A capsule is inside
// if both ends of its segment, each with its radius, are. A zonotope or a box is inside exactly if
// its corners are. The empty capsule contains only the empty set, and every capsule contains the
// empty one. Of a batch of capsules, every member must contain.
//
// Syntax:
//           mask = C.contains(p);
//           mask = C.contains(p, tol);
//           mask = C.contains(p, method);
//           mask = C.contains(p, method, tol);
//           res = C.contains(S);
//           res = C.contains(S, tol);
//           res = C.contains(S, method);
//           res = C.contains(S, method, tol);
//           res = C.contains(Z);
//           res = C.contains(Z, tol);
//           res = C.contains(Z, method);
//           res = C.contains(Z, method, tol);
//           res = C.contains(I);
//           res = C.contains(I, tol);
//           res = C.contains(I, method);
//           res = C.contains(I, method, tol);
//
// Inputs:
//           C - a capsule of dimension n
//           p - points (..., N, n), or one point (n)
//           S - a capsule of dimension n
//           Z - a zonotope of dimension n, at most 12 generators after compact
//           I - a box of dimension n
//           method - how containment is decided:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the capsule has one algorithm
//           tol - how far a point may lie outside, absolute or relative to r; default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - whether S, Z or I lies inside
//
// See also: is_intersecting, Zonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Sets --------------------------------------------------------------------------------------------

/// Raises if the set is refused: another dimension, or a zonotope with too many corners.
void aux_check_zonotope(const Capsule &C, const Zonotope &Z, const char *operation) {
    if (Z.dim() != C.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("the sets differ in dimension, " + std::to_string(C.dim()) + " and " +
                       std::to_string(Z.dim())));
    }
    if (Z.compact().nr_generators() > Zonotope::kMaxCornerGenerators) {
        CORA_FAIL(Error::not_supported,
                  std::string(operation) + ": " +
                      (std::string("a set of more than 12 generators has too many corners to "
                                   "test one by one")));
    }
}


// Points ------------------------------------------------------------------------------------------

/// Whether each of the points p (..., n, N) is within r of the axis of (c, g), the capsule being
/// nonempty: the flags (..., 1, N).
Tensor aux_points_inside(const Capsule &C, const Tensor &p, double tol) {
    const Tensor distance =
        priv_axis_distance(C.c().expand_dims(-1), C.generator().expand_dims(-1), p);
    const Tensor inside = priv_at_most(distance, C.r().expand_dims(-1).expand_dims(-1), tol);
    return (1.0 - priv_empty_mask(C)).multiply(inside);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::contains are wrong.
void aux_check_inputs(const Capsule &self, const Tol &tol_arg, const Tensor &cc, const Tensor &p) {
    check_tol(tol_arg, cc.dtype(), "contains");
    priv_check_points(self, p, "contains");
}

/// Raises if the inputs of Capsule::contains are wrong.
void aux_check_inputs(const Capsule &self, const Tol &tol_arg, const Tensor &cc, const Capsule &S) {
    check_tol(tol_arg, cc.dtype(), "contains");
    priv_check_capsules(self, S, "contains");
}

/// Raises if the inputs of Capsule::contains are wrong.
void aux_check_inputs(const Capsule &self, const Tol &tol_arg, const Tensor &cc,
                      const Zonotope &Z) {
    check_tol(tol_arg, cc.dtype(), "contains");
    aux_check_zonotope(self, Z, "contains");
}

/// Raises if the inputs of Capsule::contains are wrong.
void aux_check_inputs(const Capsule &self, const Tol &tol_arg, const Tensor &cc,
                      const Interval &I) {
    check_tol(tol_arg, cc.dtype(), "contains");
    if (!(I.dim() == self.dim() && (I.is_empty() || I.elem_rank() == 1))) {
        CORA_FAIL(Error::dimension_mismatch, "contains: the interval must be a box of dimension " +
                                                 std::to_string(self.dim()) + ", got the shape " +
                                                 shape_text(I.inf().shape()));
    }
    if (!I.is_empty()) {
        aux_check_zonotope(self, I.zonotope(), "contains");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Capsule::contains(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, cc(), p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. a flag per point: one point, or N points (..., N, n) per member, as columns
    const Tensor flags =
        aux_points_inside(*this, p.ndim() == 1 ? p.expand_dims(-1) : p.matrix_transpose(), tol)
            .squeeze(-2);
    // 3. mask
    return Mask(p.ndim() == 1 ? flags.squeeze(-1) : flags);
}

bool Capsule::contains(const Capsule &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, cc(), S);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. the ends of the axis of S, each with the radius of S
    const Tensor ends = Tensor::concat({S.cc().add(S.gc()), S.cc().subtract(S.gc())}, -1);
    // 3. how far the ends reach from the axis of this capsule
    const Tensor reach = priv_axis_distance(cc(), gc(), ends).add(S.rc());
    // 4. whether both ends lie inside
    const Tensor inside = priv_at_most(reach, rc(), tol).min(-1, true);
    // 5. which capsules are empty
    const Tensor mine = priv_empty_mask(*this), theirs = priv_empty_mask(S);
    // 6. the empty capsule is inside every capsule, and holds only the empty one
    return priv_all(theirs.maximum((1.0 - mine).multiply(inside)));
}

bool Capsule::contains(const Zonotope &Z, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, cc(), Z);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. a convex set holds a zonotope exactly if it holds its corners
    return priv_all(aux_points_inside(*this, Z.compact().corners().matrix_transpose(), tol));
}

bool Capsule::contains(const Interval &I, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, cc(), I);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. the empty box is contained in every set
    if (I.is_empty()) {
        return true;
    }
    // 3. a box is the zonotope of its axes
    const Zonotope Z = I.zonotope();
    // 4. a convex set holds a zonotope exactly if it holds its corners
    return priv_all(aux_points_inside(*this, Z.compact().corners().matrix_transpose(), tol));
}

Mask Capsule::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
