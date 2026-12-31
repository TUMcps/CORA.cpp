// priv_reach_queue - the queue of reach: the sets that enter a location, one after the other
//
// The queue starts with the initial set in its location. Each set is analysed in its location
// until its sets leave the invariant or reach t_final (priv_location_reach); the branch is stored
// and its jumps join the end of the queue. A location with an instant transition (a guard that is
// the whole space) is not analysed: the set jumps at once, its reset applied, and the branch holds
// the set at that time alone. Instant jumps that come back to a location at one time are a
// livelock: the analysis stops there, the last branch not completed and no specification of its
// location verified. The analysis stops at the first violated specification.
//
// Syntax:
//           R = priv_reach_queue(at, problem, alg, specs);
//           R = priv_reach_queue(at, problem, alg, specs, sound);
//           R = priv_reach_queue(at, problem, alg, specs, sound, poly);
//
// Inputs:
//           at - the location of an index
//           problem - the problem of HybridAutomaton::reach
//           alg - the algorithm
//           specs - the specifications with their locations
//           sound - the proven visits, taken if given (HybridAutomaton only); optional, default:
//             none
//           poly - the proven visits over polynomial zonotopes, taken if given; optional,
//             default: none
//
// Outputs:
//           R - the branches, and whether every specification held
//
// See also: HybridAutomaton::reach, ParallelHybridAutomaton::reach, priv_location_reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@location/instantReset.m
// CORA: hybridDynamics/@parallelHybridAutomaton/private/priv_checkLivelock.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/own_guard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/global/progress.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/private/priv.h"
#include "dynamics/hybrid_automaton/private/priv_sound_poly.h"
#include "dynamics/hybrid_automaton/private/priv_sound_reach.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Pending sets ------------------------------------------------------------------------------------

/// A set waiting for its location: where, when, which branch made it, and the locations it left
/// by instant jumps at this time.
struct Pending {
    Set set;
    int64_t location;
    TimeRange time;
    int64_t parent;
    std::vector<int64_t> instant = {};
    FloatBundle host = {}; ///< the set with its error boxes, for the proven visits
};

/// The specifications that are active in the location (no list: everywhere).
std::vector<Specification> aux_specs_of(const std::vector<HybridSpecification> &specs,
                                        int64_t loc) {
    std::vector<Specification> out;
    for (const HybridSpecification &s : specs) {
        if (s.locations.empty() ||
            std::find(s.locations.begin(), s.locations.end(), loc) != s.locations.end()) {
            out.push_back(s.spec);
        }
    }
    return out;
}

/// The first instant transition of a location, or null.
const Transition *aux_instant(const Location &loc) {
    for (const Transition &t : loc.transitions()) {
        if (t.is_instant()) {
            return &t;
        }
    }
    return nullptr;
}

/// The branch of an instant jump: the set at its time alone; not completed if a livelock.
ReachSet<Set> aux_instant_branch(const Pending &next, bool livelock) {
    ReachSet<Set> R;
    R.time_point = {next.set};
    R.time_point_times = {next.time};
    R.location = next.location;
    R.parent = next.parent;
    R.completed = !livelock;
    R.algorithm = "instant";
    return R;
}


// The queue ---------------------------------------------------------------------------------------

/// The state of the queue.
struct Queue {
    std::deque<Pending> pending;
    HybridReachSet out;
    bool livelock = false;
};

/// Whether every specification of the location holds for the set of an instant jump.
bool aux_instant_verified(const std::vector<Specification> &specs, const Pending &next) {
    return std::all_of(specs.begin(), specs.end(), [&](const Specification &spec) {
        return spec.check(*next.set, TimeSpan{next.time[0], next.time[1]});
    });
}

/// The first pending set: jumped on at once by an instant transition, or analysed in its location
/// until it leaves the invariant or reaches t_final; its jumps join the end of the queue.
void aux_analyse_next(const LocationAt &at, const HybridReachProblem &problem,
                      const alg::HybridStandard &a, const std::vector<HybridSpecification> &specs,
                      SoundHybridReach *sound, SoundPolyReach *poly, Queue &q) {
    Pending next = std::move(q.pending.front());
    q.pending.pop_front();
    const Location &loc = at(next.location);
    std::optional<Zonotope> U;
    if (!problem.input_set.empty()) {
        U = problem.input_set[problem.input_set.size() == 1 ? 0 : std::size_t(next.location)];
    }
    const auto branch = int64_t(q.out.branches.size());
    // the proven visit of the location
    if (sound != nullptr) {
        SoundVisit v =
            sound->visit(next.location, next.host, next.time, aux_specs_of(specs, next.location));
        v.result.R.parent = next.parent;
        q.out.branches.push_back(std::move(v.result.R));
        q.out.verified = v.result.verified;
        for (std::size_t i = 0; i < v.sets.size(); ++i) {
            GuardJump &jump = v.result.jumps[i];
            q.pending.push_back(
                {std::move(jump.set), jump.target, jump.time, branch, {}, std::move(v.sets[i])});
        }
        return;
    }
    // an instant transition: the reset at once, unless the jump comes back (a livelock)
    if (const Transition *t = poly == nullptr ? aux_instant(loc) : nullptr) {
        q.livelock = std::find(next.instant.begin(), next.instant.end(), next.location) !=
                     next.instant.end();
        q.out.branches.push_back(aux_instant_branch(next, q.livelock));
        q.out.verified = aux_instant_verified(aux_specs_of(specs, next.location), next);
        if (!q.livelock) {
            const std::optional<Zonotope> Uj = reset_input_dim(t->reset()) > 0 ? U : std::nullopt;
            std::vector<int64_t> chain = next.instant;
            chain.push_back(next.location);
            q.pending.push_back({reset_evaluate(t->reset(), *next.set, Uj), t->target(), next.time,
                                 branch, std::move(chain)});
        }
        return;
    }
    // else the sets in the location, then its jumps at the end of the queue
    const double dt = a.time_step[a.time_step.size() == 1 ? 0 : std::size_t(next.location)];
    LocationResult res =
        poly != nullptr
            ? poly->visit(next.location, next.set, next.time, aux_specs_of(specs, next.location))
            : priv_location_reach(loc, next.location, next.set, next.time, problem.t_final, U, dt,
                                  a, aux_specs_of(specs, next.location), problem.final_locations);
    res.R.parent = next.parent;
    q.out.branches.push_back(std::move(res.R));
    q.out.verified = res.verified;
    for (GuardJump &jump : res.jumps) {
        q.pending.push_back({std::move(jump.set), jump.target, jump.time, branch});
    }
}

/// Whether every visit of a location ran to its end; after one that stopped, or a livelock, the
/// jumps and the time not computed are unknown, for the specifications of every location.
bool aux_all_completed(const HybridReachSet &R) {
    return std::all_of(R.branches.begin(), R.branches.end(),
                       [](const ReachSet<Set> &b) { return b.completed; });
}

/// Whether the time window of every specification meets the horizon; the behavior in a window
/// outside it is not known, so such a specification is not verified (Specification::check). A
/// proven run compares them exactly.
bool aux_windows_meet(const std::vector<HybridSpecification> &specs, double t0, double t1,
                      bool proven) {
    const double tol = proven ? 0.0 : resolve_tol(std::nullopt);
    return std::all_of(specs.begin(), specs.end(), [&](const HybridSpecification &s) {
        const std::optional<TimeSpan> &window = s.spec.time();
        return !window || (window->first <= t1 + tol && t0 <= window->second + tol);
    });
}

/// The result with the own methods that its sets rest on: the reduction and the guard intersection.
HybridReachSet aux_with_trust(HybridReachSet out, const alg::HybridStandard &a) {
    out.trusted = sets::end_of_run().trusted;
    if (const auto *own = std::get_if<alg::OwnGuard>(&a.guard_intersect)) {
        out.trusted += (out.trusted.empty() ? "" : ", ") + own->method;
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridReachSet priv_reach_queue(const LocationAt &at, const HybridReachProblem &problem,
                                const alg::HybridStandard &a,
                                const std::vector<HybridSpecification> &specs,
                                SoundHybridReach *sound, SoundPolyReach *poly) {
    // 1. the queue starts with the initial set in its location; the result says which reach ran
    Queue q;
    q.out.proven = sound != nullptr || poly != nullptr;
    q.pending.push_back(
        {problem.initial_poly_set ? Set(*problem.initial_poly_set) : Set(*problem.initial_set),
         problem.start_location,
         {problem.t_start, problem.t_start},
         -1,
         {},
         sound != nullptr ? sound->initial_set() : FloatBundle{}});
    // 2. the branches done, counted by the progress line
    Progress branches(std::nullopt, "branches");
    // 3. one location at a time until the queue is empty, a violation or a livelock
    while (!q.pending.empty() && q.out.verified && !q.livelock) {
        aux_analyse_next(at, problem, a, specs, sound, poly, q);
        branches.step();
    }
    // 4. a time window outside the horizon is not verified
    q.out.verified = q.out.verified && (specs.empty() || aux_all_completed(q.out));
    q.out.verified = q.out.verified &&
                     aux_windows_meet(specs, problem.t_start, problem.t_final, sound != nullptr);
    // 5. the branches, with the own methods that they rest on
    return aux_with_trust(std::move(q.out), a);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
