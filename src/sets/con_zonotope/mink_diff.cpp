// mink_diff - the Minkowski difference of a constrained zonotope and a set
//
//                    cz - S = {x | x + S in cz}
//
// "exact" intersects the translates cz - v by the corners v of S (at most 12 generators).
// "inner:vertices" translates by the center of S and intersects cz + g and cz - g for each
// generator g, a subset of the difference. "inner:Vinod" scales the factors by one minus the
// support of S along the directions that the constraints give them, a subset, and gives the empty
// set if that exceeds 1. The inner methods take a zonotope or an interval. A point translates the
// set. Not a batch.
//
// Syntax:
//           cZres = cz.mink_diff(S);
//           cZres = cz.mink_diff(S, method);
//           cZres = cz.mink_diff(p);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - zonotope or interval of dimension n
//           p - point (n)
//           method - how the difference is computed:
//             "exact" (default)   intersection of translates
//             "inner:vertices"    inner approximation by the generators of S
//             "inner:Vinod"       inner approximation by scaling the factors
//
// Outputs:
//           cZres - the difference, a constrained zonotope; a subset for an inner method
//
// See also: plus, intersect, Zonotope::mink_diff
//
// References:
//    [1] M. Althoff. "On computing the Minkowski difference of zonotopes", arXiv:1512.02794, 2015.
//    [2] A. P. Vinod, A. Weiss, S. Di Cairano. "Projection-free computation of robust controllable
//        sets with constrained zonotopes", Automatica 175, 2025.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Types -------------------------------------------------------------------------------------------

/// The columns of V (n, K) once each, in order, as (n, 1) tensors.
std::vector<Tensor> aux_distinct_columns(const Tensor &V) {
    const int64_t n = V.shape()[0], K = V.shape()[1];
    const std::vector<double> v = V.data();
    std::set<std::vector<double>> seen;
    std::vector<Tensor> columns;
    for (int64_t k = 0; k < K; ++k) {
        std::vector<double> column(static_cast<std::size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            column[i] = v[i * K + k];
        }
        if (seen.insert(column).second) {
            columns.push_back(V.slice(-1, k, k + 1));
        }
    }
    return columns;
}

/// The most generators of a subtrahend whose difference is proved: one check per corner.
constexpr int64_t kProvedGenerators = 6;

/// The intersection of the translates, the zero rows and columns left in, proved to lie in cz when
/// moved by each corner of the subtrahend.
ConZonotope aux_exact_proved(const ConZonotope &cz, const std::vector<Tensor> &vertices) {
    ConZonotope D = cz.plus(vertices[0].squeeze(-1) * -1.0);
    for (std::size_t i = 1; i < vertices.size(); ++i) {
        D = priv_agreement(D, cz.plus(vertices[i].squeeze(-1) * -1.0), D.c(), D.generators());
    }
    const HostConZonotope T = priv_host_con_zonotope(cz), S = priv_host_con_zonotope(D);
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        if (!priv_held_proved({S, {}, vertices[i].data()}, T, priv_held_reach(T),
                              priv_selection_map(T, i, vertices.size()))) {
            CORA_FAIL(Error::solver_issue, "the difference is not proved to lie in the set");
        }
    }
    return D;
}

/// Intersect the translates cz - v of every vertex v of S; while the programs are checked, with a
/// proof if S has few generators.
ConZonotope aux_exact(const ConZonotope &cz, const Zonotope &S) {
    // the corners of S are its vertices (CORA lists the vertices; the same translates result)
    const std::vector<Tensor> vertices = aux_distinct_columns(S.corners().matrix_transpose());
    if (linprog_checked() && S.nr_generators() <= kProvedGenerators) {
        return aux_exact_proved(cz, vertices);
    }
    ConZonotope result = cz.plus(vertices[0].squeeze(-1) * -1.0);
    for (std::size_t i = 1; i < vertices.size(); ++i) {
        result = result.intersect(cz.plus(vertices[i].squeeze(-1) * -1.0));
    }
    return result;
}

/// Translate by the center of S and, for each generator g, intersect cz + g with cz - g.
ConZonotope aux_inner_vertices(const ConZonotope &cz, const Zonotope &S) {
    ConZonotope result = cz.plus(S.center() * -1.0);
    const Tensor &G = S.generators();
    for (int64_t i = 0; i < G.shape()[G.ndim() - 2]; ++i) {
        const Tensor g = G.slice(-2, i, i + 1).squeeze(-2);
        result = result.plus(g).intersect(result.plus(g * -1.0));
    }
    return result;
}

/// The scaling of the factors by Vinod et al.: one minus the support of S0 = S - center along the
/// direction each factor has in the pseudoinverse of [G; A].
ConZonotope aux_inner_vinod(const ConZonotope &cz, const Zonotope &S) {
    const int64_t n = cz.dim(), p = cz.A().shape()[0], N = cz.A().shape()[1];
    const Tensor lifted = Tensor::concat({cz.generators().matrix_transpose(), cz.A()}, -2);
    const Tensor pick = Tensor::concat(
        {cz.c().expand_dims(-1).eye_like(n), zeros_block(cz.c().expand_dims(-1), p, n)}, -2);
    const Tensor Gamma = lifted.pinv().matmul(pick); // (N, n)
    // the support of the centered S along row i of Gamma: sum_k |Gamma_i . g_k|
    const Tensor support = Gamma.matmul(S.generators().matrix_transpose()).abs_sum(); // (N, 1)
    const std::vector<double> s = support.data();
    for (const double v : s) {
        if (v > 1.0) {
            return ConZonotope::empty(n);
        }
    }
    const Tensor D = (support.ones_like() - support).reshape({1, N});
    return {cz.c() - S.center(),
            (cz.generators().matrix_transpose().multiply(D)).matrix_transpose(),
            cz.factor_polytope().scale_cols(D.reshape({N}))};
}


// The dispatch ------------------------------------------------------------------------------------

/// The difference of cz and the zonotope S by the method.
ConZonotope aux_difference(const ConZonotope &cz, const Zonotope &S, const std::string &method) {
    // the generic entry has checked the dimension; the rest is this class's own
    if (!methods::con_zonotope_mink_diff().has(method)) {
        CORA_FAIL(Error::wrong_value, "the method must be exact, "
                                      "inner:vertices or inner:Vinod, got '" +
                                          method + "'");
    }
    if (cz.c().ndim() != 1 || S.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported, "it supports single sets, not a batch");
    }
    if (method == "inner:vertices") {
        return aux_inner_vertices(cz, S);
    }
    if (method == "inner:Vinod") {
        return aux_inner_vinod(cz, S);
    }
    const Zonotope compacted = S.compact();
    if (compacted.nr_generators() > Zonotope::kMaxCornerGenerators) {
        CORA_FAIL(Error::not_supported, "a set of more than 12 generators has too many vertices "
                                        "to intersect one by one");
    }
    return aux_exact(cz, compacted);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope priv_difference_by(const ConZonotope &cz, const Zonotope &S,
                               const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. the method of the library
    return aux_difference(cz, S, method);
}


ConZonotope ConZonotope::mink_diff(const Tensor &p) const { return plus(p * -1.0); }

Set ConZonotope::mink_diff_impl(const ContSet &S2,
                                const std::optional<std::string> &method_arg) const {
    // 1. method
    const std::string method = method_arg.value_or("exact");
    // 2. a zonotope
    if (S2.class_id() == ClassId::zonotope) {
        return methods::con_zonotope_mink_diff().call(method, *this,
                                                      static_cast<const Zonotope &>(S2));
    }
    // 3. an interval
    if (S2.class_id() == ClassId::interval) {
        return methods::con_zonotope_mink_diff().call(method, *this,
                                                      static_cast<const Interval &>(S2).zonotope());
    }
    // 4. not implemented
    CORA_FAIL(Error::noops, "mink_diff is not implemented for ConZonotope and " + S2.class_name());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
