// reach - the reachable sets of a hybrid automaton
//
// A queue holds the sets that enter a location (first the initial set): each is analysed in its
// location until its sets leave the invariant or reach t_final, its jumps join the end of the queue
// with their uncertain times, and the location's sets are stored as one branch. The analysis stops
// when the queue is empty or a specification is violated. Instant transitions (a guard that is all
// of R^n) and output maps are not supported.
//
// Raises Error::wrong_value if the problem has not exactly one initial set, the initial set has
// another dimension than n, a flow alg::Polynomialization has no polynomial initial set,
// start_location is no location, the horizon is not finite with t_final > t_start, the number of
// input sets, step sizes or flows is neither one nor the number of locations, a flow has no steps
// for the class of its location or a time_step of its own, a specification names no location, or
// an option is out of range; Error::dimension_mismatch if an input set has another dimension than
// the inputs of its flow.
//
// Syntax:
//           R = HA.reach(problem, alg);
//           R = HA.reach(problem, alg, specs);
//           R = HA.reach(problem, custom, specs);
//           R = HA.reach(problem, name);
//           R = HA.reach(problem, name, specs);
//           R = HA.reach(problem, name, specs, options);
//
// Inputs:
//           HA - a hybrid automaton with n states
//           problem - the problem: initial_set is one zonotope of dimension n, or initial_poly_set
//             a polynomial zonotope instead (exactly one of them); start_location the location of
//             the set, numbered from 0; t_start and t_final the time horizon, t_final > t_start;
//             input_set the input sets of the flows, none, one for all locations or one per
//             location; final_locations the locations where the analysis stops
//           alg - alg::HybridStandard (default): reads time_step (one, or one per location), flow
//             (the algorithm of the flows: none for the default of each class, one, or one per
//             location), guard_intersect, check_flow, time_point_swap and check_flow_certified
//           specs - the specifications, each with the locations where it holds (none listed:
//             everywhere); optional, default: none
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           R - the branches, one per visit of a location, with their location, parent, sets and
//             times, and whether every specification held
//
// See also: Location, simulate

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/progress.h"
#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The queue ---------------------------------------------------------------------------------------

/// A set waiting for its location: where, when, and which branch made it.
struct Pending {
    Set set;
    int64_t location;
    TimeRange time;
    int64_t parent;
};


// The checks --------------------------------------------------------------------------------------

/// Whether a flow of the algorithm is alg::Polynomialization.
bool aux_polynomialization(const alg::HybridStandard &a) {
    return std::any_of(a.flow.begin(), a.flow.end(), [](const alg::FlowAlgorithm &f) {
        return f.get<alg::Polynomialization>() != nullptr;
    });
}

/// Raises if the flows of the algorithm do not fit the locations: their number, the class of each
/// flow, and a step size of their own that is not the location's.
void aux_check_flows(const HybridAutomaton &HA, const alg::HybridStandard &a) {
    // none, one for all, or one per location
    const std::size_t count = HA.locations().size();
    if (!(a.flow.size() <= 1 || a.flow.size() == count)) {
        CORA_FAIL(Error::wrong_value, "flow must hold none, one, or one algorithm per "
                                      "location (" +
                                          std::to_string(count) + "), got " +
                                          std::to_string(a.flow.size()));
    }
    // each with steps for the class of its location, and with the step size of the location
    for (std::size_t i = 0; i < count && !a.flow.empty(); ++i) {
        const alg::FlowAlgorithm &flow = a.flow[a.flow.size() == 1 ? 0 : i];
        const double dt = a.time_step[a.time_step.size() == 1 ? 0 : i];
        const bool fits =
            std::visit([&](const auto &sys) { return flow.fits(sys); }, HA.locations()[i].flow());
        if (!fits) {
            CORA_FAIL(Error::wrong_value, "the flow " + flow.name() +
                                              " has no steps for the class of the flow of "
                                              "location " +
                                              std::to_string(i));
        }
        if (!(flow.time_step() == 0 || flow.time_step() == dt)) {
            CORA_FAIL(Error::wrong_value,
                      "the flow " + flow.name() + " of location " + std::to_string(i) +
                          " has a time_step of its own; a flow takes that of the location, "
                          "time_step of alg::HybridStandard");
        }
    }
}

/// Raises if the inputs of aux_validate are wrong.
void aux_check_inputs(const HybridAutomaton &HA, const HybridReachProblem &p,
                      const alg::HybridStandard *a, const std::vector<HybridSpecification> &specs) {
    const int64_t n = HA.dim(), count = int64_t(HA.locations().size());
    // exactly one initial set, of the dimension, and the algorithm that goes with its class
    if (!(p.initial_set.has_value() != p.initial_poly_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the problem needs exactly one of initial_set and "
                              "initial_poly_set"));
    }
    if (!(p.initial_poly_set
              ? p.initial_poly_set->dim() == n
              : (p.initial_set->center().expand_dims(-1).shape() == std::vector<int64_t>({n, 1}) &&
                 p.initial_set->generators().matrix_transpose().ndim() == 2))) {
        CORA_FAIL(Error::wrong_value,
                  "the initial set must be one set of the dimension " + std::to_string(n));
    }
    // the algorithm goes with the class of the initial set
    if (!(a == nullptr || !aux_polynomialization(*a) || p.initial_poly_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the flow alg::Polynomialization needs initial_poly_set (the "
                              "polynomial zonotope alg \"poly\" starts from one)"));
    }
    if (!(p.start_location >= 0 && p.start_location < count)) {
        CORA_FAIL(Error::wrong_value, "start_location must be a location from 0 to " +
                                          std::to_string(count - 1) + ", got " +
                                          std::to_string(p.start_location));
    }
    if (!(std::isfinite(p.t_start) && std::isfinite(p.t_final) && p.t_final > p.t_start)) {
        CORA_FAIL(Error::wrong_value, "t_final must be finite and after t_start, got " +
                                          std::to_string(p.t_start) + " and " +
                                          std::to_string(p.t_final));
    }
    // one input set for all locations or one each, of the columns of each B
    const std::size_t inputs = p.input_set.size();
    if (!(inputs <= 1 || inputs == std::size_t(count))) {
        CORA_FAIL(Error::wrong_value, "input_set must hold none, one, or one per location (" +
                                          std::to_string(count) + "), got " +
                                          std::to_string(inputs));
    }
    for (std::size_t i = 0; i < std::size_t(count) && inputs > 0; ++i) {
        const Zonotope &U = p.input_set[inputs == 1 ? 0 : i];
        if (!(U.center().ndim() == 1 && U.dim() == HA.locations()[i].input_dim())) {
            CORA_FAIL(Error::dimension_mismatch, "the input set of location " + std::to_string(i) +
                                                     " must have the dimension " +
                                                     std::to_string(HA.locations()[i].input_dim()) +
                                                     " of the columns of its B, got " +
                                                     std::to_string(U.dim()));
        }
    }
    // the step sizes, and the locations the specifications name
    if (a != nullptr && !(a->time_step.size() == 1 || a->time_step.size() == std::size_t(count))) {
        CORA_FAIL(Error::wrong_value, "time_step must hold one step size or one per location (" +
                                          std::to_string(count) + "), got " +
                                          std::to_string(a->time_step.size()));
    }
    // the flows: none, one or one per location, each fits its location and takes its step size
    if (a != nullptr) {
        aux_check_flows(HA, *a);
    }
    for (const HybridSpecification &s : specs) {
        for (int64_t loc : s.locations) {
            if (!(loc >= 0 && loc < count)) {
                CORA_FAIL(Error::wrong_value, "a specification names the location " +
                                                  std::to_string(loc) + ", but there are " +
                                                  std::to_string(count));
            }
        }
    }
}

/// The checks of the problem, the algorithm and the specifications against the automaton.
void aux_validate(const HybridAutomaton &HA, const HybridReachProblem &p,
                  const alg::HybridStandard *a, const std::vector<HybridSpecification> &specs) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(HA, p, a, specs);
    }
}


// The specifications per location -----------------------------------------------------------------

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

/// Raises if the inputs of HybridAutomaton::reach are wrong.
void aux_check_inputs(const HybridAutomaton &HA, const HybridReachProblem &p,
                      const alg::HybridReach &alg, const std::vector<HybridSpecification> &specs) {
    const auto &a = std::get<alg::HybridStandard>(alg);
    validate_options(a);
    aux_validate(HA, p, &a, specs);
}

/// Raises if the inputs of HybridAutomaton::reach with an algorithm of one's own are wrong.
void aux_check_inputs(
    const HybridAutomaton &HA, const HybridReachProblem &p,
    const alg::Algorithm<HybridReachSet(const HybridAutomaton &, const HybridReachProblem &,
                                        const std::vector<HybridSpecification> &)> &alg,
    const std::vector<HybridSpecification> &specs) {
    validate_options(alg);
    aux_validate(HA, p, nullptr, specs);
}


// The steps ---------------------------------------------------------------------------------------

/// The first pending set analysed in its location until it leaves the invariant or reaches t_final:
/// its sets are stored as one branch, its jumps join the end of the queue.
void aux_analyse_next(const HybridAutomaton &HA, const HybridReachProblem &problem,
                      const alg::HybridStandard &a, const std::vector<HybridSpecification> &specs,
                      std::deque<Pending> &queue, HybridReachSet &out) {
    const Pending next = std::move(queue.front());
    queue.pop_front();
    const auto loc = std::size_t(next.location);
    std::optional<Zonotope> U;
    if (!problem.input_set.empty()) {
        U = problem.input_set[problem.input_set.size() == 1 ? 0 : loc];
    }
    const double dt = a.time_step[a.time_step.size() == 1 ? 0 : loc];
    LocationResult res = priv_location_reach(
        HA.locations()[loc], next.location, next.set, next.time, problem.t_final, U, dt, a,
        aux_specs_of(specs, next.location), problem.final_locations);
    // the branch, then its jumps at the end of the queue
    res.R.parent = next.parent;
    const auto branch = int64_t(out.branches.size());
    out.branches.push_back(std::move(res.R));
    out.verified = res.verified;
    for (GuardJump &jump : res.jumps) {
        queue.push_back({std::move(jump.set), jump.target, jump.time, branch});
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridReachSet HybridAutomaton::reach(const HybridReachProblem &problem,
                                      const alg::HybridReach &alg,
                                      const std::vector<HybridSpecification> &specs) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, problem, alg, specs);
    }

    // 1. the algorithm of the standard form
    const auto &a = std::get<alg::HybridStandard>(alg);
    // 2. the reachable sets of the branches
    HybridReachSet out;
    // 3. the queue starts with the initial set in its location
    std::deque<Pending> queue{
        {problem.initial_poly_set ? Set(*problem.initial_poly_set) : Set(*problem.initial_set),
         problem.start_location,
         {problem.t_start, problem.t_start},
         -1}};
    // 4. the branches done, counted by the progress line
    Progress branches(std::nullopt, "branches");
    // 5. one location at a time, first come first served, until the queue is empty or a violation
    while (!queue.empty() && out.verified) {
        aux_analyse_next(*this, problem, a, specs, queue, out);
        branches.step();
    }
    // 6. the branches
    return out;
}


// An algorithm of one's own -----------------------------------------------------------------------

HybridReachSet HybridAutomaton::reach(
    const HybridReachProblem &problem,
    const alg::Algorithm<HybridReachSet(const HybridAutomaton &, const HybridReachProblem &,
                                        const std::vector<HybridSpecification> &)> &alg,
    const std::vector<HybridSpecification> &specs) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg, specs);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
