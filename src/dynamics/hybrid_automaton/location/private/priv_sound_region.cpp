// priv_sound_region - a guard or an invariant of the proven hybrid reach over polynomial zonotopes
//
// A region is a polytope or a level set. A set certainly misses a polytope where a row lies beyond
// its zonotope, and a level set where the range of a constraint over the box of that zonotope
// excludes it, or no point of the box satisfies an equality. The part of a crossing in a polytope
// is the cut of priv_sound_cut in the first basis; in a level set it is the box of the sets, cut to
// the equalities, then the first equality solved on it.
//
// Syntax:
//           bool away = priv_region_misses(region, S);
//           std::optional<PolyZonotope> R = priv_region_cut(region, sets, method);
//
// Inputs:
//           region - the guard or the invariant
//           S - a set
//           sets - the sets of a crossing
//           method - the guard intersection with its options
//
// Outputs:
//           away - whether no state of S is in the region
//           R - the enclosure of the states of the sets in the region, none if there is none
//
// See also: priv_sound_cut, priv_sound_poly

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/GuardRegionMissFloat.lean
// CORALean: HybridDynamics/Operations/GuardRegionCutFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/location/private/priv_sound_region.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the zonotope of the set.
Interval aux_box(const PolyZonotope &S) { return S.zonotope().interval(); }

/// Whether no point of the box satisfies the constraint f = 0 (equality) or f <= 0.
bool aux_missed(const tensor::Expr &f, bool equality, int64_t n, const Interval &B) {
    const std::optional<tensor::DynExpr> tree = tensor::priv_dyn_expr(f);
    const std::vector<double> lo = B.inf().data(), hi = B.sup().data();
    std::vector<Iv> box;
    box.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        box.push_back({lo[i], hi[i]});
    }
    tensor::DynRanges ranges;
    if (tensor::priv_dyn_regular(*tree, box, ranges)) {
        const Iv r = tensor::priv_dyn_range(*tree, box, ranges);
        if (0.0 < r.lo || (equality && r.hi < 0.0)) {
            return true;
        }
    }
    return equality && !LevelSet(f, n, CompOp::eq).tighten_domain(B);
}


// Splitting ---------------------------------------------------------------------------------------

/// The index of the longest of the h generators (h, n) given row by row, the first of equal ones.
std::size_t aux_longest(const std::vector<double> &G, std::size_t h, std::size_t n) {
    std::size_t best = 0;
    double longest = 0.0;
    for (std::size_t j = 0; j < h; ++j) {
        // the squared length, summed from the last entry
        double length = 0.0;
        for (std::size_t i = n; i-- > 0;) {
            length = G[j * n + i] * G[j * n + i] + length;
        }
        if (j == 0 || !(length <= longest)) {
            best = j;
            longest = length;
        }
    }
    return best;
}

/// The two halves of Z (with a generator) along its longest one, on either side of the center.
std::pair<Zonotope, Zonotope> aux_halves(const Zonotope &Z) {
    const std::size_t n = std::size_t(Z.dim()), m = std::size_t(Z.nr_generators());
    const std::vector<double> c = Z.center().data();
    std::vector<double> G = Z.generators().data();
    const std::size_t j = aux_longest(G, m, n);
    std::vector<double> below = c, above = c;
    for (std::size_t i = 0; i < n; ++i) {
        const double half = G[j * n + i] * 0.5;
        below[i] = c[i] + -half;
        above[i] = c[i] + half;
        G[j * n + i] = half;
    }
    const Tensor gens = Tensor::like(Z.generators(), G, {int64_t(m), int64_t(n)});
    const auto at = [&](const std::vector<double> &center) {
        return Zonotope(Tensor::like(Z.center(), center, {int64_t(n)}), gens);
    };
    return {at(below), at(above)};
}


// The cut -----------------------------------------------------------------------------------------

/// The cut by a polytope: the first member of priv_sound_cut over the zonotopes of the sets.
std::optional<PolyZonotope> aux_cut(const Polytope &P, const std::vector<PolyZonotope> &sets,
                                    const alg::GuardIntersect &method) {
    const HostRows rows = priv_float_rows(P);
    std::vector<FloatBundle> bundles;
    bundles.reserve(sets.size());
    for (const PolyZonotope &S : sets) {
        bundles.push_back({priv_float_from(S.zonotope())});
    }
    // the plane of a guard that is a hyperplane alone
    const bool hyperplane = rows.A.empty() && rows.Ae.size() == 1;
    const std::optional<HostPlane> plane =
        hyperplane ? std::optional(HostPlane{rows.Ae.front(), rows.be.front()}) : std::nullopt;
    const std::optional<FloatBundle> cut = priv_sound_cut(bundles, rows, plane, method);
    if (!cut) {
        return std::nullopt;
    }
    const Set Z = priv_float_set({cut->front()}, sets.front().center());
    return PolyZonotope(Z.as<Zonotope>());
}

/// The cut by a level set: the box of the sets cut to the equalities, the first one solved on it.
std::optional<PolyZonotope> aux_cut(const LevelSet &G, const std::vector<PolyZonotope> &sets) {
    Interval B = aux_box(sets.front());
    for (std::size_t i = 1; i < sets.size(); ++i) {
        B = B.unite(aux_box(sets[i]));
    }
    std::vector<tensor::Expr> eqs;
    for (std::size_t i = 0; i < G.equations().size(); ++i) {
        if (G.comp_ops()[i] == CompOp::eq) {
            eqs.push_back(G.equations()[i]);
        }
    }
    // the inequalities only decide misses
    if (eqs.empty()) {
        return PolyZonotope(B);
    }
    const std::optional<Interval> tight =
        LevelSet(eqs, G.dim(), std::vector<CompOp>(eqs.size(), CompOp::eq)).tighten_domain(B);
    if (!tight) {
        return std::nullopt;
    }
    return LevelSet(eqs.front(), G.dim(), CompOp::eq).intersect(PolyZonotope(*tight));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_all_pieces(const Zonotope &Z, int depth,
                     const std::function<bool(const Zonotope &)> &test) {
    // 1. the test of the whole set
    if (test(Z)) {
        return true;
    }
    // 2. no split left, or nothing to split: the halves would be the set
    if (depth <= 0 || Z.nr_generators() == 0) {
        return false;
    }
    // 3. the longest generator halved
    const auto [below, above] = aux_halves(Z);
    // 4. both halves
    return priv_all_pieces(below, depth - 1, test) && priv_all_pieces(above, depth - 1, test);
}

std::string priv_region_refused(const Region &region) {
    // 1. the level set of the region, none for a polytope
    const auto *G = std::get_if<LevelSet>(&region);
    // 2. a polytope is covered
    if (G == nullptr) {
        return "";
    }
    // 3. a level set whose constraints are trees
    const bool trees =
        std::all_of(G->equations().begin(), G->equations().end(),
                    [](const tensor::Expr &f) { return tensor::priv_dyn_expr(f).has_value(); });
    return trees ? "" : "a level set has an operation that the expression trees lack";
}

bool priv_region_misses(const Region &region, const PolyZonotope &S, int depth) {
    // 1. a polytope: a row beyond the zonotope of the set
    if (const auto *P = std::get_if<Polytope>(&region)) {
        return priv_float_misses({priv_float_from(S.zonotope())}, priv_float_rows(*P));
    }
    // 2. a level set: every piece of the zonotope misses some constraint
    const auto &G = std::get<LevelSet>(region);
    return priv_all_pieces(S.zonotope(), depth, [&](const Zonotope &Z) {
        // a constraint that no point of the box satisfies
        const Interval B = Z.interval();
        for (std::size_t i = 0; i < G.equations().size(); ++i) {
            if (aux_missed(G.equations()[i], G.comp_ops()[i] == CompOp::eq, G.dim(), B)) {
                return true;
            }
        }
        return false;
    });
}

std::optional<PolyZonotope> priv_region_cut(const Region &region,
                                            const std::vector<PolyZonotope> &sets,
                                            const alg::GuardIntersect &method) {
    // 1. a polytope guard by the zonotopes, a level set guard by the boxes
    if (const auto *P = std::get_if<Polytope>(&region)) {
        return aux_cut(*P, sets, method);
    }
    // 2. a level set guard
    return aux_cut(std::get<LevelSet>(region), sets);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
