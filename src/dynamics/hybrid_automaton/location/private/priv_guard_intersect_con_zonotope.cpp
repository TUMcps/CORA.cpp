// priv_guard_intersect_con_zonotope - the guard intersection by constrained zonotopes
//
// Each set is reduced to guard_order (Girard) and cut by the guard (its rows kept on the factors,
// ConZonotope::cut); per basis B the intervals of the images B' of the cuts, from fm_passes
// Fourier- Motzkin passes or the dual certificates of linear programs (priv_box_cut), are united
// and mapped back. Several bases give a zonotope bundle. A basis that is orthogonal only up to
// rounding widens the member by the interval enclosure of (I - B B') x over the reduced sets
// (priv_defect).
//
// Syntax:
//           std::optional<Set> S = priv_guard_intersect_con_zonotope(R, guard, B, order, box,
//             fm_passes);
//           std::optional<Set> S = priv_guard_intersect_con_zonotope(R, guard, B, order, box,
//             fm_passes, dense);
//
// Inputs:
//           R - the sets that meet the guard
//           guard - the guard (any polytope)
//           B - the bases (n, n)
//           order - the order of the reduction first
//           box - how a cut is boxed (alg::CutBox), fm_passes - the passes of fm and both
//           dense - true: a generator per axis in every interval; optional, default false
//
// Outputs:
//           S - the enclosure (a zonotope, or a bundle for several bases); none if empty
//
// See also: priv_guard_intersect, priv_calc_basis

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   12-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_conZonotope.m
// CORALean: HybridDynamics/Operations/GuardIntersectPolytopeHFloat.lean
// CORALean: HybridDynamics/Operations/OrthDefectFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set reduced to the order (a bundle member by member).
Set aux_reduced(const Set &S, int order) {
    if (S.is<Zonotope>()) {
        return Set(S.as<Zonotope>().reduce(order));
    }
    return Set(S.as<ZonoBundle>().reduce(order));
}

/// A reduced set as a constrained zonotope (a bundle through its conversion).
ConZonotope aux_con_zonotope(const Set &S) {
    if (S.is<Zonotope>()) {
        return ConZonotope(S.as<Zonotope>());
    }
    return S.as<ZonoBundle>().con_zonotope();
}

/// The sets reduced to the order (returned in `reduced`) and their cuts by the guard.
std::vector<ConZonotope::Cut> aux_reduced_cuts(const std::vector<Set> &R, const Polytope &guard,
                                               int order, std::vector<Set> &reduced) {
    std::vector<ConZonotope::Cut> cut;
    reduced.reserve(R.size());
    cut.reserve(R.size());
    for (const Set &S : R) {
        reduced.push_back(aux_reduced(S, order));
        cut.push_back(aux_con_zonotope(reduced.back()).cut(guard));
    }
    return cut;
}

/// The union of the intervals of the cuts in the basis with the transpose Bt (boxed by the
/// method); none if every one is empty.
std::optional<Interval> aux_union_of_cuts(const std::vector<ConZonotope::Cut> &cut,
                                          const Tensor &Bt, alg::CutBox box, int fm_passes) {
    std::optional<Interval> I;
    for (const ConZonotope::Cut &K : cut) {
        const Interval part = priv_box_cut(K.linear_map(Bt), box, fm_passes);
        if (!part.is_empty()) {
            I = I ? I->unite(part) : part;
        }
    }
    return I;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The enclosure of the sets R meeting the guard: each set reduced and cut by the guard, the cuts
/// boxed per basis in B; none if every cut is empty in some basis.
// NOLINT(length): the steps of one basis, one statement each
std::optional<Set> priv_guard_intersect_con_zonotope(const std::vector<Set> &R,
                                                     const Polytope &guard,
                                                     const std::vector<Tensor> &B, int guard_order,
                                                     alg::CutBox box, int fm_passes, bool dense) {
    // 1. the reduced sets, and their cuts by the guard
    std::vector<Set> reduced;
    const std::vector<ConZonotope::Cut> cut = aux_reduced_cuts(R, guard, guard_order, reduced);
    // 2. the members of the bundle
    std::vector<Zonotope> parts;
    // 3. one member per basis
    for (const Tensor &basis : B) {
        // 3.a the transposed basis, to map the cuts into it
        const Tensor Bt = basis.matrix_transpose();
        // 3.b the union of the intervals of the cuts in the basis
        const std::optional<Interval> I = aux_union_of_cuts(cut, Bt, box, fm_passes);
        // 3.c no enclosure where every cut is empty
        if (!I) {
            return std::nullopt;
        }
        // 3.d the union back in the state space
        Zonotope member = priv_box_zonotope(*I, dense).linear_map(basis);
        // 3.e widened by the interval of (I - B B') x, for a basis orthogonal only up to rounding
        if (const auto defect = priv_defect(basis, reduced, dense)) {
            member = member.plus(*defect);
        }
        // 3.f the member
        parts.push_back(std::move(member));
    }
    // 4. one member is a zonotope, several are their bundle
    return priv_bundle(std::move(parts));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
