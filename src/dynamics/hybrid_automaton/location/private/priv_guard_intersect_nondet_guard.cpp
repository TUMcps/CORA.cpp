// priv_guard_intersect_nondet_guard - the guard intersection of uncertain guards (nondetGuard)
//
// Per basis B, the sets are enclosed by the interval enclosure of their images B'R, united, and
// mapped back; that zonotope is cut by the guard (its rows kept on the factors, ConZonotope::cut),
// and the cut is enclosed by its box in the same basis (priv_box_cut: Fourier-Motzkin passes,
// the dual certificates of linear programs, or both). Several bases give a bundle. A basis that is
// orthogonal only up to rounding widens the parallelotope and the member by the interval enclosure
// of (I - B B') x (priv_defect).
//
// Syntax:
//           std::optional<Set> S = priv_guard_intersect_nondet_guard(R, guard, B, box, fm_passes);
//           std::optional<Set> S = priv_guard_intersect_nondet_guard(R, guard, B, box, fm_passes,
//             dense);
//
// Inputs:
//           R - the sets that meet the guard
//           guard - the guard (any polytope)
//           B - the bases (n, n)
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
// CORA: hybridDynamics/@location/guardIntersect_nondetGuard.m
// CORALean: HybridDynamics/Operations/GuardIntersectNondetHFloat.lean
// CORALean: HybridDynamics/Operations/OrthDefectFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The union of the intervals of the sets in the basis with the transpose Bt; none if every
/// interval is empty.
std::optional<Interval> aux_union_in_basis(const std::vector<Set> &R, const Tensor &Bt) {
    std::optional<Interval> I;
    for (const Set &S : R) {
        const Interval hull = S->linear_map(Bt)->interval();
        if (!hull.is_empty()) {
            I = I ? I->unite(hull) : hull;
        }
    }
    return I;
}

/// An interval of the basis as a zonotope back in the state space, plus the defect if there is one.
Zonotope aux_in_state_space(const Interval &I, const Tensor &basis,
                            const std::optional<Zonotope> &defect, bool dense) {
    Zonotope Z = priv_box_zonotope(I, dense).linear_map(basis);
    if (defect) {
        Z = Z.plus(*defect);
    }
    return Z;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The enclosure of the sets R meeting the guard, per basis in B; none if a cut is empty.
// NOLINT(length): the steps of one basis, one statement each
std::optional<Set> priv_guard_intersect_nondet_guard(const std::vector<Set> &R,
                                                     const Polytope &guard,
                                                     const std::vector<Tensor> &B, alg::CutBox box,
                                                     int fm_passes, bool dense) {
    // 1. the members of the bundle
    std::vector<Zonotope> parts;
    // 2. one member per basis
    for (const Tensor &basis : B) {
        // 2.a the transposed basis, to map the sets into it
        const Tensor Bt = basis.matrix_transpose();
        // 2.b the union of the intervals of the sets in the basis
        const std::optional<Interval> I = aux_union_in_basis(R, Bt);
        // 2.c no enclosure where every set is empty
        if (!I) {
            return std::nullopt;
        }
        // 2.d the interval of (I - B B') x, for a basis that is orthogonal only up to rounding
        const std::optional<Zonotope> defect = priv_defect(basis, R, dense);
        // 2.e the union back in the state space, widened by the defect
        const Zonotope Z = aux_in_state_space(*I, basis, defect, dense);
        // 2.f the interval of the cut of that zonotope by the guard, in the basis
        const Interval cut = priv_box_cut(ConZonotope(Z).cut(guard).linear_map(Bt), box, fm_passes);
        // 2.g an empty part leaves no enclosure
        if (cut.is_empty()) {
            return std::nullopt;
        }
        // 2.h the cut back in the state space, widened by the defect
        parts.push_back(aux_in_state_space(cut, basis, defect, dense));
    }
    // 3. one member is a zonotope, several are their bundle
    return priv_bundle(std::move(parts));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
