// is_intersecting - whether a zonotope and a zonotope, a box or points intersect
//
// "approx" can say true for disjoint sets. A point meets Z if it lies in Z, as decided by an exact
// contains with the tolerance tol, whatever the method. Not a batch.
//
// Syntax:
//           res = Z.is_intersecting(S);
//           res = Z.is_intersecting(S, method);
//           res = Z.is_intersecting(S, method, tol);
//           res = Z.is_intersecting(I);
//           res = Z.is_intersecting(I, method);
//           res = Z.is_intersecting(I, method, tol);
//           mask = Z.is_intersecting(p);
//           mask = Z.is_intersecting(p, method);
//           mask = Z.is_intersecting(p, method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope of dimension n
//           I - a box of dimension n
//           p - points (..., n), one per row
//           method - how the intersection is decided:
//             "exact" (default)   a linear program
//             "approx"            the boxes only
//           tol - how far S is enlarged in every coordinate; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - whether the sets intersect
//           mask - for points, one flag per point (...): whether it lies in Z
//
// See also: contains, intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the boxes around Z and S, S enlarged by tol, overlap in every coordinate.
bool aux_boxes_overlap(const Zonotope &Z, const Interval &S, double tol) {
    const Interval box = Z.interval();
    const Tensor apart = box.inf().subtract(S.sup() + tol).maximum(S.inf() - tol - box.sup());
    return apart.max().item() <= 0;
}

/// Whether c1 + G1 a = c2 + G2 b + e, |a|, |b| <= 1, |e| <= tol has a solution: the point c2 - c1
/// is in the zonotope with the generators [G1 G2 tol I], a linear program.
bool aux_overlap_exact(const Zonotope &Z, const Zonotope &S, double tol) {
    const Tensor slack = Z.center().expand_dims(-1).eye_like(Z.dim()) * tol;
    const Zonotope sum = Zonotope(
        (Z.center().expand_dims(-1) * 0.0).squeeze(-1),
        (Tensor::concat(
             {Z.generators().matrix_transpose(), S.generators().matrix_transpose(), slack}, -1))
            .matrix_transpose());
    const double scaling = priv_zonotope_norm(
        priv_host_zonotope(sum), (S.center().expand_dims(-1) - Z.center().expand_dims(-1)).data());
    return scaling <= 1 || within_tol(scaling, 1, default_tol(Z.center().dtype()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::is_intersecting are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype(), "is_intersecting");
    // two zonotopes: a program on the sum, or the boxes around them
    priv_check_zonotopes(self, S, "is_intersecting");
    // the method, then the batch: the centers as columns
    const Tensor mine = c.expand_dims(-1), theirs = S.center().expand_dims(-1);
    priv_check_intersecting(method, mine, theirs, "is_intersecting");
}

/// Raises if the inputs of Zonotope::is_intersecting are wrong.
void aux_check_inputs(const Zonotope &self, const Interval &I, const Tol &tol_arg, const Tensor &c,
                      const std::string &method) {
    // a box is the zonotope of its axes
    priv_check_box(self, I, "is_intersecting");
    check_tol(tol_arg, c.dtype(), "is_intersecting");
    priv_check_intersecting(method, c.expand_dims(-1), I.inf().expand_dims(-1), "is_intersecting");
}

/// Raises if the inputs of Zonotope::is_intersecting are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const std::string &method,
                      const Tensor &p) {
    check_tol(tol_arg, c.dtype(), "is_intersecting");
    // points are in the set or not: both types decide by containment
    priv_check_intersecting_points(method, c, p, "is_intersecting");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::is_intersecting(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. exact: the sets overlap; approx: the boxes overlap
    return method == "exact" ? aux_overlap_exact(*this, S, tol)
                             : aux_boxes_overlap(*this, S.interval(), tol);
}

bool Zonotope::is_intersecting(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I, tol_arg, c_, method);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. the empty box intersects nothing
    if (I.is_empty()) {
        return false;
    }
    // 3. exact: the sets overlap; approx: the boxes overlap
    return method == "exact" ? aux_overlap_exact(*this, I.zonotope(), tol)
                             : aux_boxes_overlap(*this, I, tol);
}

Mask Zonotope::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, method, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. a point intersects if the zonotope contains it
    return contains(p, "exact", tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
