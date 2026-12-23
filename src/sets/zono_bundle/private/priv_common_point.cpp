// priv_common_point - whether the members of a zonotope bundle have no common point
//
// The program of a common point x of the members: x free, per member its factors b_i in [-1, 1]
// and its error e_i in [0, 0], with x - G_i b_i - e_i = c_i. The bundle is proved empty where the
// program is proved empty in exact arithmetic (a Farkas certificate); false says nothing.
//
// Syntax:
//           bool apart = priv_bundle_proved_disjoint(bundle);
//
// Inputs:
//           bundle - a bundle
//
// Outputs:
//           apart - whether no point is proved to lie in every member
//
// See also: priv_linear_programs, linprog_certify

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORALean: ContSet/ZonoBundle/Float/Operations/DisjointExact.lean
// CORA.cpp only: CORA asks the polytope of the bundle (isempty)
// CORA.cpp: coracpp/zonoBundle/common_point

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
