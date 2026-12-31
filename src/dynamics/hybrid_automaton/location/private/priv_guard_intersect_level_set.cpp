// priv_guard_intersect_level_set - the enclosure of a level set guard crossing
//
// The union of the intervals of the sets, each contracted to the guard (kept as it is where that
// fails), as a polynomial zonotope, intersected with the guard (LevelSet::intersect)
// [1, Sec. 3.2]. Only the instances with level set guards run this file.
//
// Syntax:
//           std::optional<Set> S = priv_guard_intersect_level_set(R, guard);
//
// Inputs:
//           R - the sets of one crossing
//           guard - the level set guard
//
// Outputs:
//           S - the enclosure; none if the intersection is empty
//
// See also: priv_guard_intersect
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_levelSet.m
// CORALean: HybridDynamics/Operations/LocationGuardLevelSetFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval of a set contracted to the guard; the interval itself where the contraction
/// fails or is empty (domain tightening needs equalities).
Interval aux_contracted(const Set &S, const LevelSet &guard) {
    Interval I = S->interval();
    try {
        if (const std::optional<Interval> tight = guard.tighten_domain(I)) {
            I = *tight;
        }
    } catch (const Error &) {
        I = S->interval();
    }
    return I;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The enclosure of the sets R meeting the level set guard: the polynomial zonotope of the union of
/// their intervals, each contracted to the guard, intersected with the guard; none if empty.
std::optional<Set> priv_guard_intersect_level_set(const std::vector<Set> &R,
                                                  const LevelSet &guard) {
    // 1. the union of the intervals of the sets, none before the first
    std::optional<Interval> box;
    // 2. each set's interval, contracted to the guard, joined to the union
    for (const Set &S : R) {
        // 2.a the interval of the set, contracted to the guard
        const Interval I = aux_contracted(S, guard);
        // 2.b joined with the union so far
        box = box ? box->unite(I) : I;
    }
    // 3. the guard intersected with the polynomial zonotope of the union
    const std::optional<PolyZonotope> P = guard.intersect(PolyZonotope(*box));
    // 4. no enclosure where the intersection is empty
    if (!P) {
        return std::nullopt;
    }
    // 5. the enclosure
    return Set(*P);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
