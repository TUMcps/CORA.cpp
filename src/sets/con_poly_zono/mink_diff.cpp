// mink_diff - the Minkowski difference of a constrained polynomial zonotope
//
// P - S = {x | x + s in P for all s in S}. For a zonotope or an interval: P in dependent form
// (dependent) is shifted by the center of S, then for every generator g the set is intersected with
// itself: (R + g) and (R - g). For a polytope, a constrained zonotope or a zonotope bundle: the
// intersection of P - v over the vertices v of S. The result encloses the difference; it is the
// difference itself for a convex P only (CORALean: ConPolyZono.minkDiff_not_inner), although CORA
// calls the method 'exact'. The factors double with every generator and grow k-fold with k
// vertices.
//
// Syntax:
//           cPZ = P.mink_diff(S);
//           cPZ = P.mink_diff(S, "exact");
//           cPZ = P.mink_diff(p);
//
// Inputs:
//           P - a constrained polynomial zonotope of dimension n
//           S - a zonotope, interval, polytope, constrained zonotope or bundle of dimension n
//           p - a point (n)
//           method - the type CORA names (optional):
//             "exact" (default)   the difference, enclosed
//
// Outputs:
//           cPZ - a set that holds the difference; an empty S is Error::empty_set
//
// Guarantee: outer
//
// See also: intersect, dependent, ContSet::mink_diff
//
// References:
//    [1] M. Althoff. "On computing the Minkowski difference of zonotopes", arXiv:1512.02794, 2015.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Row k of the matrix (k, n).
Tensor aux_row(const Tensor &M, int64_t k) { return M.slice(0, k, k + 1).squeeze(0); }

/// The difference with a zonotope.
ConPolyZono aux_by_generators(const ConPolyZono &P, const Zonotope &Z) {
    const Tensor &G = Z.generators();
    if (G.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "it supports a single set, not a batch");
    }
    ConPolyZono R = P.dependent().plus(Z.center() * -1.0);
    for (int64_t i = 0; i < G.shape()[0]; ++i) {
        const Tensor g = aux_row(G, i);
        R = R.plus(g).intersect(R.plus(g * -1.0));
    }
    return R;
}

/// The difference with the convex hull of the vertices V (k, n).
ConPolyZono aux_by_vertices(const ConPolyZono &P, const Tensor &V) {
    if (V.shape()[0] == 0) {
        CORA_FAIL(Error::empty_set, "the subtrahend is empty");
    }
    const ConPolyZono D = P.dependent();
    ConPolyZono R = D.plus(aux_row(V, 0) * -1.0);
    for (int64_t k = 1; k < V.shape()[0]; ++k) {
        R = R.intersect(D.plus(aux_row(V, k) * -1.0));
    }
    return R;
}


/// The difference with S2 by what S2 is.
ConPolyZono aux_difference(const ConPolyZono &P, const ContSet &S2) {
    // a zonotope or an interval, by its generators
    if (S2.class_id() == ClassId::zonotope) {
        return aux_by_generators(P, static_cast<const Zonotope &>(S2));
    }
    if (S2.class_id() == ClassId::interval) {
        return aux_by_generators(P, static_cast<const Interval &>(S2).zonotope());
    }
    // a convex set with vertices
    if (S2.class_id() == ClassId::polytope || S2.class_id() == ClassId::con_zonotope ||
        S2.class_id() == ClassId::zono_bundle) {
        return aux_by_vertices(P, S2.vertices());
    }
    CORA_FAIL(Error::noops, "mink_diff is not implemented for ConPolyZono and " + S2.class_name());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::mink_diff are wrong.
void aux_check_inputs(const ConPolyZono &self, const ContSet &S2, const std::string &method) {
    if (method != "exact") {
        CORA_FAIL(Error::not_supported, "its method is 'exact', not '" + method + "'");
    }
    if (S2.dim() != self.dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::mink_diff(const Tensor &p) const { return plus(p * -1.0); }

Set ConPolyZono::mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const {
    // 1. the method and the dimension
    aux_check_inputs(*this, S2, method.value_or("exact"));
    // 2. the difference by the class of S2
    return aux_difference(*this, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
