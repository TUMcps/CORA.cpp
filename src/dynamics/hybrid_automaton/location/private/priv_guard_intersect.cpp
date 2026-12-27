// priv_guard_intersect - the enclosures of the guard intersections of the reachable sets
//
// The hits are grouped by guard, and each group is split where its set indices have a gap, so
// that one group is one crossing of a guard (a split-off part goes to the front of the list).
// A hyperplane guard crossed by time-interval sets keeps only the sets whose flow may point into
// it (priv_check_flow; a failure keeps them all). The method then encloses the intersection per
// basis of priv_calc_basis; empty intersections are dropped. A level set guard has one method of
// its own (priv_guard_intersect_level_set).
//
// Syntax:
//           std::vector<GuardIntersection> G = priv_guard_intersect(loc, hits, R, U, method);
//           std::vector<GuardIntersection> G = priv_guard_intersect(loc, hits, R, U, method,
//             check_flow);
//           std::vector<GuardIntersection> G = priv_guard_intersect(loc, hits, R, U, method,
//             check_flow, dense);
//           std::vector<GuardGroup> groups = priv_guard_groups(hits);
//
// Inputs:
//           loc - the location
//           hits - which sets meet which guards (priv_pot_int)
//           R - the reachable sets of the location
//           U - the input set in the state space (B U + c)
//           method - alg::ZonoGirard, alg::NondetGuard or alg::ConZonotopeGuard
//           check_flow - false: no flow check of the sets of a crossing; optional, default true
//           dense - true: a generator per axis in every interval; optional, default false
//
// Outputs:
//           G - per crossing the transition, the first and the last set index, and the set
//
// See also: priv_calc_basis, priv_check_flow, priv_guard_intersect_level_set
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Computing reachable sets of hybrid systems using a
//        combination of zonotopes and polytopes", Nonlinear Analysis: Hybrid Systems 4(2), 2010.
//    [2] A. Girard, C. Le Guernic. "Zonotope/hyperplane intersection for hybrid systems
//        reachability analysis", HSCC 2008.
//    [3] M. Althoff, B. H. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.
//    [4] S. Bak, S. Bogomolov, M. Althoff. "Time-triggered conversion of guards for reachability
//        analysis of hybrid automata", FORMATS 2017.
//    [5] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.
//    [6] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The enclosure -----------------------------------------------------------------------------------

/// The sets whose flow may point into the guard (priv_check_flow), all of them if the check fails.
std::vector<Set> aux_check_flow(const Location &loc, const Polytope &guard, std::vector<Set> P,
                                const Zonotope &U_state) {
    try {
        return priv_check_flow(loc, guard, P, U_state);
    } catch (const Error &) {
        return P; // the sets stay if the check fails
    }
}

/// The same for a level set guard.
std::vector<Set> aux_check_flow(const Location &loc, const LevelSet &guard, std::vector<Set> P,
                                const Zonotope &U_state) {
    try {
        return priv_check_flow(loc, guard, P, U_state);
    } catch (const Error &) {
        return P; // the sets stay if the check fails
    }
}

/// The enclosure of one crossing by the chosen method.
std::optional<Set> aux_enclose(const Location &loc, const std::vector<Set> &P,
                               const Polytope &guard, const Zonotope &U_state,
                               const alg::GuardIntersect &method, bool dense) {
    return std::visit(
        [&](const auto &m) -> std::optional<Set> {
            using M = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<M, alg::HyperplaneMap> ||
                          std::is_same_v<M, alg::Pancake>) {
                return std::nullopt; // these map the set before the crossing (aux_map_start)
            } else {
                const std::vector<Tensor> B = priv_calc_basis(loc, P, guard, m.enclose, U_state);
                if constexpr (std::is_same_v<M, alg::ZonoGirard>) {
                    return priv_guard_intersect_zono_girard(P, guard, B, dense);
                } else if constexpr (std::is_same_v<M, alg::NondetGuard>) {
                    return priv_guard_intersect_nondet_guard(P, guard, B, m.box, m.fm_passes,
                                                             dense);
                } else if constexpr (std::is_same_v<M, alg::PolytopeGuard>) {
                    const alg::ConZonotopeGuard cut = m.cut();
                    return priv_guard_intersect_con_zonotope(P, guard, B, cut.guard_order, cut.box,
                                                             cut.fm_passes, dense);
                } else {
                    return priv_guard_intersect_con_zonotope(P, guard, B, m.guard_order, m.box,
                                                             m.fm_passes, dense);
                }
            }
        },
        method);
}

/// The crossing of the sets of a group: the set at its start, which must be before the guard.
HyperplaneCrossing aux_crossing(const GuardGroup &group, const ReachSet<Set> &R, bool time_point,
                                const Polytope &guard) {
    const int64_t first = group.sets.front() - (time_point ? 1 : 0);
    if (first < 0 || priv_meets(guard, R.time_point[std::size_t(first)])) {
        CORA_FAIL(
            Error::not_supported,
            std::string("the guard intersections hyperplane_map and pancake need a set before "
                        "the guard; the first set of the location meets it already"));
    }
    // the box of the sets over the crossing, and the longest of its steps
    const auto last = std::size_t(group.sets.back() - (time_point ? 1 : 0));
    Interval over = R.time_interval[std::size_t(first)]->interval();
    double dt = 0;
    for (std::size_t k = std::size_t(first); k <= last; ++k) {
        over = over.unite(R.time_interval[k]->interval());
        dt = std::max(dt, R.time_interval_times[k][1] - R.time_interval_times[k][0]);
    }
    return {priv_zonotopes(R.time_point[std::size_t(first)]).front(), over, dt,
            int(last) - int(first) + 1};
}

/// The set before the crossing taken to the guard, a hyperplane.
Set aux_map_start(const Location &loc, const HyperplaneCrossing &K, const Polytope &guard,
                  const Zonotope &U_state, const alg::GuardIntersect &method) {
    if (!priv_is_hyperplane(guard)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the guard intersections hyperplane_map and pancake need a guard "
                              "with an equality constraint, a hyperplane"));
    }
    if (const auto *map = std::get_if<alg::HyperplaneMap>(&method)) {
        return priv_guard_intersect_hyperplane_map(loc, K, guard, U_state, *map);
    }
    return priv_guard_intersect_pancake(loc, K, guard, U_state, std::get<alg::Pancake>(method));
}

/// The guard numbers that were hit, ascending and without repeats.
std::vector<int64_t> aux_guard_numbers(const std::vector<int64_t> &transitions) {
    std::vector<int64_t> guards = transitions;
    std::sort(guards.begin(), guards.end());
    guards.erase(std::unique(guards.begin(), guards.end()), guards.end());
    return guards;
}

/// The sets of each guard, in the order of the hits.
std::vector<GuardGroup> aux_group_sets(const GuardHits &hits, const std::vector<int64_t> &guards) {
    std::vector<GuardGroup> groups;
    for (int64_t g : guards) {
        GuardGroup group{g, {}};
        for (std::size_t k = 0; k < hits.sets.size(); ++k) {
            if (hits.transitions[k] == g) {
                group.sets.push_back(hits.sets[k]);
            }
        }
        groups.push_back(std::move(group));
    }
    return groups;
}

/// Splits the group at its first gap: the sets after the gap stay, the ones before go to the front.
void aux_split_at_gap(std::vector<GuardGroup> &groups, std::size_t counter) {
    const std::vector<int64_t> sets = groups[counter].sets;
    for (std::size_t i = 0; i + 1 < sets.size(); ++i) {
        if (sets[i + 1] == sets[i] + 1) {
            continue;
        }
        const int64_t g = groups[counter].transition;
        groups[counter].sets.assign(sets.begin() + std::ptrdiff_t(i) + 1, sets.end());
        groups.insert(groups.begin(),
                      GuardGroup{g, {sets.begin(), sets.begin() + std::ptrdiff_t(i) + 1}});
        break;
    }
}

/// The enclosure of one crossing: a level set by the method of Kochdumper et al. (HSCC 2020), a
/// polytope by the method; a hyperplane keeps the sets whose flow may point into it first.
std::optional<Set> aux_enclose_crossing(const Location &loc, const GuardGroup &group,
                                        const std::vector<Set> &sets, const Zonotope &U_state,
                                        const alg::GuardIntersect &method, bool check_flow,
                                        bool dense) {
    const Region &region = loc.transitions()[std::size_t(group.transition)].guard();
    std::vector<Set> P;
    P.reserve(group.sets.size());
    for (int64_t j : group.sets) {
        P.push_back(sets[std::size_t(j)]);
    }
    // a level set is crossed only where the flow points out along its gradient
    if (const auto *level = std::get_if<LevelSet>(&region)) {
        if (check_flow) {
            P = aux_check_flow(loc, *level, std::move(P), U_state);
            if (P.empty()) {
                return std::nullopt;
            }
        }
        return priv_guard_intersect_level_set(P, *level);
    }
    const Polytope &guard = std::get<Polytope>(region);
    // a hyperplane is crossed only where the flow points into it
    if (check_flow && priv_is_hyperplane(guard)) {
        P = aux_check_flow(loc, guard, std::move(P), U_state);
        if (P.empty()) {
            return std::nullopt;
        }
    }
    return aux_enclose(loc, P, guard, U_state, method, dense);
}

/// The enclosure of the crossing of a group: of its sets, or of the set before them.
std::optional<Set> aux_enclose_group(const Location &loc, const GuardGroup &group, bool time_point,
                                     const ReachSet<Set> &R, const Zonotope &U_state,
                                     const alg::GuardIntersect &method, bool check_flow,
                                     bool dense) {
    const Region &region = loc.transitions()[std::size_t(group.transition)].guard();
    const auto *guard = std::get_if<Polytope>(&region);
    if (guard != nullptr && priv_maps_start(method)) {
        return aux_map_start(loc, aux_crossing(group, R, time_point, *guard), *guard, U_state,
                             method);
    }
    return aux_enclose_crossing(loc, group, time_point ? R.time_point : R.time_interval, U_state,
                                method, check_flow && !time_point, dense);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The hits of each guard (in the order of the guard numbers), split at every gap of the set
/// indices; the first part of a split goes to the front of the list.
std::vector<GuardGroup> priv_guard_groups(const GuardHits &hits) {
    // 1. the guard numbers that were hit, ascending
    const std::vector<int64_t> guards = aux_guard_numbers(hits.transitions);
    // 2. the sets of each guard, in the order of the hits
    std::vector<GuardGroup> groups = aux_group_sets(hits, guards);
    // 3. each group split at its first gap
    for (std::size_t counter = 0; counter < groups.size(); ++counter) {
        aux_split_at_gap(groups, counter);
    }
    // 4. the groups
    return groups;
}


// The enclosures ----------------------------------------------------------------------------------

/// The enclosure of each crossing of a guard: the transition, the first and the last set index,
/// and the set; crossings with an empty enclosure are dropped.
std::vector<GuardIntersection> priv_guard_intersect(const Location &loc, const GuardHits &hits,
                                                    const ReachSet<Set> &R, const Zonotope &U_state,
                                                    const alg::GuardIntersect &method,
                                                    bool check_flow, bool dense) {
    // 1. the enclosures
    std::vector<GuardIntersection> out;
    // 2. every crossing of a guard
    for (const GuardGroup &group : priv_guard_groups(hits)) {
        // 2.a its enclosure, where the flow check applies to time-interval sets only
        const std::optional<Set> S =
            aux_enclose_group(loc, group, hits.time_point, R, U_state, method, check_flow, dense);
        // 2.b kept where it is not empty
        if (S) {
            out.push_back({group.transition, group.sets.front(), group.sets.back(), *S});
        }
    }
    // 3. the enclosures
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
