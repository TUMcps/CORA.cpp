// mink_diff - the Minkowski difference of a polytope and a set
//
//                    P - S = {x | x + S in P}
//
// Method "exact" lowers the offset of every row by the support function of S along it (the set is
// empty if that is Inf) and the offset of an equality by the least value of S along it, which must
// equal the largest. Method "exact:vertices" intersects the translates P - v of a vertex v of S (a
// polytope) or, for a zonotope or an interval, shifts by -center and intersects the pairs P + g and
// P - g of its generators. R^n stays R^n. A point p gives P - p. Not a batch.
//
// Syntax:
//           Pres = P.mink_diff(S);
//           Pres = P.mink_diff(S, method);
//           Pres = P.mink_diff(p);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           S - a set of dimension n with a support function
//           p - point (n)
//           method - how the difference is computed:
//             "exact" (default)   by the support function of S
//             "exact:vertices"    by translates of the vertices or generators of S
//
// Outputs:
//           Pres - the difference, in halfspace form
//
// See also: Polytope::plus, Polytope::minus, Polytope::intersect
//
// References:
//    [1] M. Althoff. "On computing the Minkowski difference of zonotopes", arXiv:1512.02794, 2015.
//    [2] M. Wetzlinger, V. Kotsev, A. Kulmburg, M. Althoff. "Implementation of polyhedral
//        operations in CORA 2024", ARCH24.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/minkDiff.m
// CORA: contSet/@polytope/private/priv_minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/within_tol.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// By the support function -------------------------------------------------------------------------

/// The difference by the support function of S along the rows.
Polytope aux_exact(const Polytope &P, const ContSet &S) {
    const Polytope::Constraints C = P.constraints();
    HostH H = priv_host_h(C);
    const int64_t n = P.dim();
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        const double upper = S.support_function(priv_vector_tensor(C.A, H.A[i])).item();
        if (std::isinf(upper)) {
            return Polytope::empty(n);
        }
        H.b[i] -= upper;
    }
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        // an equality needs S flat along it: the least and the largest value agree
        Row negated = H.Ae[i];
        for (double &x : negated) {
            x = -x;
        }
        const double upper = S.support_function(priv_vector_tensor(C.A, H.Ae[i])).item();
        const double lower = -S.support_function(priv_vector_tensor(C.A, negated)).item();
        if (!within_tol(lower, upper)) {
            return Polytope::empty(n);
        }
        H.be[i] -= lower;
    }
    const Polytope::Constraints R = priv_tensors_h(C.A, H);
    return {R.A, R.b, R.Ae, R.be};
}


// By shifts ---------------------------------------------------------------------------------------

/// The intersection of the translates P - v of the vertices v (rows of V).
Polytope aux_vertex_translates(const Polytope &P, const Tensor &V) {
    Polytope result = P.minus(V.slice(-2, 0, 1).squeeze(-2));
    for (int64_t k = 1; k < V.size(-2); ++k) {
        result = result.intersect(P.minus(V.slice(-2, k, k + 1).squeeze(-2)));
    }
    return result;
}

/// The difference by shifts: for a polytope the translates of its vertices; for a zonotope or an
/// interval the center, then the pair P + g and P - g of every generator.
Polytope aux_by_vertices(const Polytope &P, const ContSet &S) {
    switch (S.class_id()) {
    case ClassId::polytope:
        // the translates of the vertices of S
        return aux_vertex_translates(
            P, priv_points_tensor(P.is_h_rep() ? P.A() : P.V(), P.dim(),
                                  priv_polytope_vertices(static_cast<const Polytope &>(S))));
    case ClassId::interval:
    case ClassId::zonotope: {
        const Zonotope Z = S.class_id() == ClassId::interval
                               ? static_cast<const Interval &>(S).zonotope()
                               : static_cast<const Zonotope &>(S);
        Polytope result = P.minus(Z.center());
        for (int64_t k = 0; k < Z.nr_generators(); ++k) {
            const Tensor g = Z.generators().slice(-2, k, k + 1).squeeze(-2);
            result = result.plus(g).intersect(result.minus(g));
        }
        return result;
    }
    default:
        CORA_FAIL(Error::noops, "mink_diff: no 'exact:vertices' for a " + S.class_name());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::mink_diff(const Tensor &p) const { return plus(-p); }

Set Polytope::mink_diff_impl(const ContSet &S2,
                             const std::optional<std::string> &method_arg) const {
    // 1. method
    const std::string method = method_arg.value_or("exact");
    // 2. the generic entry checks only the dimension: the method and the batch are this class's
    if (method != "exact" && method != "exact:vertices") {
        CORA_FAIL(Error::wrong_value,
                  "mink_diff: the method must be exact or exact:vertices, got '" + method + "'");
    }
    // 3. a single polytope
    if ((is_h_rep() ? A_ : V_).ndim() != 2) {
        CORA_FAIL(Error::not_supported, "mink_diff: it supports a single polytope, not a batch");
    }
    // 4. R^n
    if (priv_is_fullspace(*this)) {
        return inf(dim());
    }
    // 5. exact or by the vertices
    return method == "exact" ? aux_exact(*this, S2) : aux_by_vertices(*this, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
