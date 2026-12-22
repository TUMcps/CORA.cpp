// priv_pot_int - the guards that the reachable sets of a location meet
//
// Every time-interval set (the time-point sets if there are none) is tested against every guard
// whose target is not a final location: a guard is certified disjoint from a set if a row lies
// strictly beyond it, b < -h(-a) with h the support function rounded up; a bundle is disjoint if
// one of its members is. An equality of a guard is read as its two rows (docs/cora-differences.md).
// A hyperplane that is crossed at a step may be read at the time point there (priv_pin_crossing).
//
// Syntax:
//           GuardHits hits = priv_pot_int(loc, R, final_locations);
//
// Inputs:
//           loc - the location
//           R - its reachable sets
//           final_locations - targets that are not followed
//
// Outputs:
//           hits - per hit the transition and the set; time_point if the sets are time points
//
// See also: priv_pin_crossing, priv_guard_intersect, priv_location_reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/potInt.m
// CORALean: HybridDynamics/Operations/LocationPotInt.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows (a, b) of A x <= b, and each equality Ae x = be as the two rows Ae x <= be and
/// -Ae x <= -be.
std::vector<std::pair<Tensor, double>> aux_rows(const Polytope::Constraints &C) {
    std::vector<std::pair<Tensor, double>> rows;
    const auto add = [&](const Tensor &M, const Tensor &offsets, double sign) {
        const std::vector<double> b = offsets.data();
        for (std::size_t i = 0; i < b.size(); ++i) {
            rows.emplace_back(sign * M.slice(-2, int64_t(i), int64_t(i) + 1).squeeze(-2),
                              sign * b[i]);
        }
    };
    add(C.A, C.b, 1.0);
    if (C.Ae.numel() > 0) {
        add(C.Ae, C.be, 1.0);
        add(C.Ae, C.be, -1.0);
    }
    return rows;
}

/// Whether some row lies strictly beyond the zonotope: b < -h(-a).
bool aux_row_beyond(const Zonotope &Z, const std::vector<std::pair<Tensor, double>> &rows) {
    for (const auto &[row, offset] : rows) {
        if (offset < -Z.support_function(-row).item()) {
            return true;
        }
    }
    return false;
}

/// Adds the hits of one guard: every set that meets it, unless its target is a final location.
void aux_add_hits(const Transition &trans, int64_t index, const std::vector<Set> &sets,
                  const std::vector<int64_t> &final_locations, GuardHits &hits) {
    if (std::count(final_locations.begin(), final_locations.end(), trans.target()) > 0) {
        return;
    }
    // a level set meets a set if its constraints may hold on the interval enclosure of the set
    const auto *level = std::get_if<LevelSet>(&trans.guard());
    const Polytope::Constraints guard =
        level ? Polytope::Constraints{} : std::get<Polytope>(trans.guard()).constraints();
    for (std::size_t j = 0; j < sets.size(); ++j) {
        if (level ? level->is_intersecting(*sets[j], numerics::kGuardMeet)
                  : priv_may_meet(guard, sets[j])) {
            hits.transitions.push_back(index);
            hits.sets.push_back(int64_t(j));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Whether the set may meet the polytope of C: no row lies strictly beyond it, b < -h(-a) (see the
/// docstring of the file for the bundle and the equalities).
bool priv_may_meet(const Polytope::Constraints &C, const Set &S) {
    // 1. the rows of A x <= b, and each equality Ae x = be as the rows Ae x <= be and -Ae x <= -be
    const std::vector<std::pair<Tensor, double>> rows = aux_rows(C);
    // 2. a set is disjoint if one of its zonotopes has a row strictly beyond it
    for (const Zonotope &Z : priv_zonotopes(S)) {
        if (aux_row_beyond(Z, rows)) {
            return false;
        }
    }
    // 3. no row is beyond the set
    return true;
}


// The pairs ---------------------------------------------------------------------------------------

/// The guards that the sets of R meet: per hit the transition and the set index, ordered by guard.
GuardHits priv_pot_int(const Location &loc, const ReachSet<Set> &R,
                       const std::vector<int64_t> &final_locations) {
    // 1. the sets to test: the time-interval sets, the time-point sets if there are none
    GuardHits hits;
    const bool points = R.time_interval.empty();
    const std::vector<Set> &sets = points ? R.time_point : R.time_interval;
    // 2. whether the hits are time points
    hits.time_point = points;
    // 3. every guard against every set, guard by guard
    for (std::size_t i = 0; i < loc.transitions().size(); ++i) {
        aux_add_hits(loc.transitions()[i], int64_t(i), sets, final_locations, hits);
    }
    // 4. the hits
    return hits;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
