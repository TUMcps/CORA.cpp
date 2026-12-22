// priv_linear_programs - the linear programs of a zonotope bundle on the host
//
// The emptiness of a bundle and the containment of a constrained zonotope in a zonotope are
// answered by the programs of the factor polytope of the constrained zonotope of the bundle; the
// exact disjointness of the members by the program of a common point and its certificate.
//
// Syntax:
//           bool empty = priv_bundle_is_empty(bundle);
//           bool apart = priv_bundle_proved_disjoint(bundle);
//           bool in = priv_con_zonotope_in_zonotope(A, B, tol);
//
// Inputs:
//           bundle - a bundle
//           A - a constrained zonotope (a single set)
//           B - a zonotope (a single set)
//           tol - the tolerance of the comparison with the offset of a facet
//
// Outputs:
//           R - the answer of the function
//
// See also: ZonoBundle::con_zonotope, ConZonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORALean: ContSet/ZonoBundle/Float/Operations/DisjointExact.lean
// CORA.cpp only: CORA asks the polytope of the bundle (isempty, contains); here the constrained
// CORA.cpp: coracpp/zonoBundle/linear_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the largest value of A along the facet normal k (row k of C) is at most the offset d,
/// up to tol.
bool aux_below_facet(const ConZonotope &A, const Tensor &C, std::size_t k, double d, double tol) {
    const Tensor row = C.slice(-2, int64_t(k), int64_t(k) + 1).squeeze(-2);
    const double largest = A.support_function_range(row).sup().item();
    return largest <= d || within_tol(largest, d, tol);
}

/// One row of numbers per member.
using Columns = std::vector<std::vector<double>>;

/// The program of a common point x of the members: x free, then per member its factors in [-1, 1]
/// and its error in [0, 0] (a zonotope here has no error box); rows x - G_i b_i - e_i = c_i and the
/// bounds as rows (lower, then upper). Stored numbers only: nothing is rounded.
LinProg aux_common_point(const Columns &c, const Columns &G) {
    // 1. the numbers of coordinates and variables
    const std::size_t n = c.front().size(), k = c.size();
    std::size_t N = n;
    for (const std::vector<double> &Gi : G) {
        N += Gi.size() / n + n;
    }
    // 2. the rows of every member, and the bounds of its variables
    LinProg lp;
    lp.n = int(N);
    lp.Aeq.assign(k * n * N, 0.0);
    std::vector<std::pair<std::size_t, double>> lo, up;
    for (std::size_t i = 0, at = n; i < k; ++i) {
        const std::size_t h = G[i].size() / n;
        for (std::size_t r = 0; r < n; ++r) {
            double *row = lp.Aeq.data() + (i * n + r) * N;
            row[r] = 1.0;
            for (std::size_t j = 0; j < h; ++j) {
                row[at + j] = -G[i][j * n + r];
            }
            row[at + h + r] = -1.0;
            lp.beq.push_back(c[i][r]);
        }
        for (std::size_t j = 0; j < h + n; ++j) {
            lo.emplace_back(at + j, j < h ? 1.0 : -0.0);
            up.emplace_back(at + j, j < h ? 1.0 : 0.0);
        }
        at += h + n;
    }
    // 3. -x_j <= -lo_j, then x_j <= up_j
    const std::size_t m = lo.size() + up.size();
    lp.Aineq.assign(m * N, 0.0);
    for (std::size_t b = 0; b < m; ++b) {
        const bool lower = b < lo.size();
        const auto &[j, rhs] = lower ? lo[b] : up[b - lo.size()];
        lp.Aineq[b * N + j] = lower ? -1.0 : 1.0;
        lp.bineq.push_back(rhs);
    }
    return lp;
}

/// The centers and generators of the members, none if a number is not finite (it proves nothing).
std::optional<std::pair<Columns, Columns>> aux_finite_members(const ZonoBundle &bundle) {
    std::pair<Columns, Columns> out;
    for (const Zonotope &Z : bundle.zonotopes()) {
        out.first.push_back(Z.center().data());
        out.second.push_back(Z.generators().data());
        for (const std::vector<double> *v : {&out.first.back(), &out.second.back()}) {
            if (!std::all_of(v->begin(), v->end(), [](double x) { return std::isfinite(x); })) {
                return std::nullopt;
            }
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_bundle_is_empty(const ZonoBundle &bundle) {
    // 1. the bundle as a constrained zonotope: empty if the programs of its factors are
    return bundle.con_zonotope().factor_programs().is_empty();
}

bool priv_bundle_proved_disjoint(const ZonoBundle &bundle) {
    // 1. the centers and the generators of the members
    const auto members = aux_finite_members(bundle);
    // 2. a number that is not finite proves nothing
    if (!members) {
        return false;
    }
    // 3. the program of a common point proved empty in exact arithmetic (a Farkas certificate)
    const LinProg lp = aux_common_point(members->first, members->second);
    return linprog_certify(lp, {std::vector<double>(std::size_t(lp.n), 0.0)}).front().empty;
}

bool priv_con_zonotope_in_zonotope(const ConZonotope &A, const Zonotope &B, double tol) {
    // 1. A without redundant rows and generators
    const ConZonotope inner = A.compact();
    // 2. an empty set lies in every set
    if (inner.factor_programs().is_empty()) {
        return true;
    }
    // 3. the facets of B
    const Polytope P = B.polytope();
    // 4. the offsets of the facets
    const std::vector<double> d = P.b().data();
    // 5. the largest value of A along every facet normal of B stays below the facet's offset
    for (std::size_t k = 0; k < d.size(); ++k) {
        if (!aux_below_facet(inner, P.A(), k, d[k], tol)) {
            return false;
        }
    }
    // 6. A lies in B
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
