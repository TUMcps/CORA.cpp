// contains - whether a capsule contains points, a capsule, a zonotope or a box
//
// tol is a distance to the axis, absolute or relative to r (as within_tol). A capsule is inside
// if the two balls at the ends of its axis are: their centers are within r - S.r of the axis. A
// zonotope or a box is inside exactly if its corners are (at most 12 generators). The empty
// capsule contains only the empty set, and every capsule the empty one. The points answer a mask,
// one flag per point; of a batch of sets, every member.
// CORA's second and third outputs (the certificate and the scaling) are not returned.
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
//           p - points (..., N, n), or one point (n)
//           S, Z, I - a capsule, a zonotope or a box of the dimension of C
//           tol - how far a point may lie outside; default: the repository tolerance
//           method - a string
//
// Outputs:
//           mask - per point, whether it is within r of the axis
//
// See also: is_intersecting, Zonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Sets --------------------------------------------------------------------------------------------

/// Why the set is refused, if it is: another dimension, or a zonotope with too many corners.
detail::Refusal aux_zonotope_refusal(const Capsule &C, const Zonotope &Z) {
    if (Z.dim() != C.dim())
        return std::pair{Error::dimension_mismatch, "the sets differ in dimension, " +
                                                        std::to_string(C.dim()) + " and " +
                                                        std::to_string(Z.dim())};
    if (Z.compact().nr_generators() > Zonotope::kMaxCornerGenerators)
        return std::pair{Error::not_supported,
                         std::string("a set of more than 12 generators has too many corners to "
                                     "test one by one")};
    return std::nullopt;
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

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Capsule::contains(const Tensor &p, Tol tol_arg) const {
    detail::Entry entry;
    const double tol = resolve_tol(entry, tol_arg, cc().dtype(), "contains");
    const detail::Refusal refusal = priv_points_refusal(*this, p);
    CORA_CHECK(!refusal, refusal->first, [&] { return "contains: " + refusal->second; });
    // a point, or N points (..., N, n) per member, as CORA's columns (..., n, N): a flag each
    const Tensor flags =
        aux_points_inside(*this, p.ndim() == 1 ? p.expand_dims(-1) : p.matrix_transpose(), tol)
            .squeeze(-2);
    return Mask(p.ndim() == 1 ? flags.squeeze(-1) : flags);
}

bool Capsule::contains(const Capsule &S, Tol tol_arg) const {
    detail::Entry entry;
    const double tol = resolve_tol(entry, tol_arg, cc().dtype(), "contains");
    CORA_CHECK(S.dim() == dim(), Error::dimension_mismatch, [&] {
        return "contains: the capsules differ in dimension, " + std::to_string(dim()) + " and " +
               std::to_string(S.dim());
    });
    // the ends of the axis of S, each with the radius of S
    const Tensor ends = Tensor::concat({S.cc().add(S.gc()), S.cc().subtract(S.gc())}, -1);
    const Tensor reach = priv_axis_distance(cc(), gc(), ends).add(S.rc());
    const Tensor inside = priv_at_most(reach, rc(), tol).min(-1, true);
    // the empty capsule is inside every capsule, and holds only the empty one
    const Tensor mine = priv_empty_mask(*this), theirs = priv_empty_mask(S);
    return priv_all(theirs.maximum((1.0 - mine).multiply(inside)));
}

bool Capsule::contains(const Zonotope &Z, Tol tol_arg) const {
    detail::Entry entry;
    const double tol = resolve_tol(entry, tol_arg, cc().dtype(), "contains");
    const detail::Refusal refusal = aux_zonotope_refusal(*this, Z);
    CORA_CHECK(!refusal, refusal->first, [&] { return "contains: " + refusal->second; });
    // a convex set holds a zonotope exactly if it holds its corners
    return priv_all(aux_points_inside(*this, Z.compact().corners().matrix_transpose(), tol));
}

bool Capsule::contains(const Interval &I, Tol tol_arg) const {
    detail::Entry entry;
    const double tol = resolve_tol(entry, tol_arg, cc().dtype(), "contains");
    CORA_CHECK(I.dim() == dim() && (I.is_empty() || I.elem_rank() == 1), Error::dimension_mismatch,
               [&] {
                   return "contains: the interval must be a box of dimension " +
                          std::to_string(dim()) + ", got the shape " + shape_text(I.inf().shape());
               });
    // the empty box is contained in every set
    if (I.is_empty()) return true;
    // a box is the zonotope of its axes
    const Zonotope Z = I.zonotope();
    const detail::Refusal refusal = aux_zonotope_refusal(*this, Z);
    CORA_CHECK(!refusal, refusal->first, [&] { return "contains: " + refusal->second; });
    return priv_all(aux_points_inside(*this, Z.compact().corners().matrix_transpose(), tol));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
