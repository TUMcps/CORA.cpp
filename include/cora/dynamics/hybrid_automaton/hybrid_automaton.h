// hybrid_automaton - the class of hybrid automata of linear, parametric and nonlinear locations
//
//           x' = f_l(x, u) in location l while x in inv_l;   x+ = reset(x) when x in a guard
//
// The locations are numbered from 0 in the order given; a transition names its target by that
// number. reach computes the reachable sets of every location the initial set reaches until
// t_final, one branch per visit of a location, and checks the specifications on the way; simulate
// follows runs through the jumps; identify fits an automaton to trajectories.
//
// Syntax:
//           HybridAutomaton HA(name, locations);
//
// Inputs:
//           name - the name of the automaton, any string
//           locations - its locations, numbered from 0 in this order; they share the number of
//             states, and every transition targets one of them
//
// Outputs:
//           HA - the hybrid automaton of these locations
//
// See also: cora/dynamics/hybrid_automaton/location/location.h, cora/dynamics/algorithms.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/hybridAutomaton.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/milinprog.h"
#include "cora/global/options.h"
#include "cora/global/options_by_name.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace cora::dynamics {
// Reachability ------------------------------------------------------------------------------------

/// What reach of a hybrid automaton is asked.
struct HybridReachProblem {
    std::optional<sets::Zonotope> initial_set = std::nullopt; ///< the initial set
    /// Instead of initial_set: R0 as a polynomial zonotope, for nonlinear flows that run
    /// alg::Polynomialization or alg::Linearization on polynomial zonotopes.
    std::optional<sets::PolyZonotope> initial_poly_set = std::nullopt;
    int64_t start_location = 0; ///< the location of the initial set, 0-based
    double t_start = 0;         ///< the start time
    double t_final = 0;         ///< the time horizon, after t_start
    /// The input sets of the flows: none (no input), one for every location, or one per location
    ///, each a zonotope of the input space of its flow's B.
    std::vector<sets::Zonotope> input_set = {};
    /// Locations where the analysis stops: jumps into them are not followed.
    std::vector<int64_t> final_locations = {};

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("initial_set", &HybridReachProblem::initial_set),
                               field("initial_poly_set", &HybridReachProblem::initial_poly_set),
                               field("start_location", &HybridReachProblem::start_location),
                               field("t_start", &HybridReachProblem::t_start),
                               field("t_final", &HybridReachProblem::t_final),
                               field("input_set", &HybridReachProblem::input_set),
                               field("final_locations", &HybridReachProblem::final_locations));
    }
};

/// A specification that holds in some locations.
struct HybridSpecification {
    /// The specification that the reachable sets are checked against.
    specification::Specification spec;
    std::vector<int64_t> locations = {}; ///< where it is active, 0-based; empty: everywhere
};

/// What reach returns: the branches in the order they were computed, and
/// whether every specification held; reach stops at the first violation.
struct HybridReachSet {
    /// The visits of the locations, each with its location and the branch that started it.
    std::vector<ReachSet<sets::Set>> branches;
    /// Whether every specification holds on every set, those of instant jumps too; false after a
    /// livelock, a visit that stopped early or a window outside the horizon. Without a
    /// specification there is nothing to violate: true, also for a run that was cut short.
    bool verified = true;
    /// Whether the proven reach ran, whose sets, times and jumps hold every run, up to rounding to
    /// nearest; false: the guard intersections of guard_intersect, not proven.
    bool proven = false;
    /// The own methods that the sets rest on, which nothing checks: the reduction (ReductionScope)
    /// and the guard intersection (alg::OwnGuard); else "".
    std::string trusted = "";
};


// Simulation --------------------------------------------------------------------------------------

/// What simulate is asked: runs from initial_state (n) or (M, n) in start_location (or one per
/// run) from t_start to t_final under the input: constant (m), or one per step (K, m) or (M, K, m).
struct HybridSimulationProblem {
    /// The initial state of the simulation.
    Tensor initial_state;
    int64_t start_location = 0;                ///< 0-based
    std::vector<int64_t> start_locations = {}; ///< one per run instead
    /// The start time of the simulation.
    double t_start = 0;
    /// The final time of the simulation.
    double t_final = 0;
    /// The input: constant (m), or one per step (K, m) or (M, K, m).
    std::optional<Tensor> input = std::nullopt;
    double time_step = 0.01; ///< the points of the runs and the steps of the inputs
};


// The Mixed-Integer Encoding ----------------------------------------------------------------------

/// The runs that dynamics_encoding_milp encodes.
struct HybridMilpProblem {
    /// The times of the states, increasing; a jump happens on one of them.
    std::vector<double> t;
    /// The set of the initial state, required.
    std::optional<sets::Set> initial_set = std::nullopt;
    /// The location of the initial state, 0-based.
    int64_t start_location = 0;
    /// The sets of the deviation of the input: none ({0}), one, or one per location.
    std::vector<sets::Set> input_set = {};
    /// The nominal inputs (m) or (K, m), K equal pieces of the horizon: none, one, or one per
    /// location.
    std::vector<Tensor> input = {};
};

/// The constants of dynamics_encoding_milp.
struct HybridMilpOptions {
    /// No state, input or deviation of the input exceeds it in any component.
    double state_bound = 1e5;
    /// A guard that does not hold is missed by at least this much in one of its rows.
    double guard_gap = numerics::kGuardGap;
};

/// The runs of an automaton as a mixed-integer program.
struct HybridMilp {
    /// The constraints and integer variables; the cost is zero.
    MiLinProg program;
    /// The variables of the state x(t_i) before a jump at t_i: states[i][r].
    std::vector<std::vector<int>> states;
    /// The variables of the state after the jump at t_i, x(t_i) without one.
    std::vector<std::vector<int>> states_after;
    /// The variables of the deviation of the input on [t_i, t_{i+1}): inputs[i][k].
    std::vector<std::vector<int>> inputs;
    /// The binaries of the location after t_i: locations[i][j].
    std::vector<std::vector<int>> locations;
};


// The Automaton -----------------------------------------------------------------------------------

/// A hybrid automaton: locations with a flow, an invariant and the transitions that leave them.
class HybridAutomaton {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::string name_;                ///< the name of the automaton
    std::vector<Location> locations_; ///< the locations

  public:
    // Construction --------------------------------------------------------------------------------

    /// The automaton of the locations, which must all have the same number of states; every
    /// target names one of them.
    HybridAutomaton(std::string name, std::vector<Location> locations);


    // Basic ---------------------------------------------------------------------------------------

    /// The name of the automaton.
    const std::string &name() const noexcept { return name_; }

    /// The locations of the automaton.
    const std::vector<Location> &locations() const noexcept { return locations_; }

    /// The number of states.
    int64_t dim() const { return locations_.front().dim(); }


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const HybridAutomaton &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const HybridAutomaton &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The location to simulate the run x (K, n) from: of those whose
    /// invariant holds x(0), the one whose flow follows the run best.
    int64_t best_initial_location(const Tensor &x, double time_step,
                                  const std::optional<Tensor> &u = std::nullopt) const;

    /// The record of display, repr and to_json, see the file display.cpp.
    Record record() const;

    /// The runs at the times of the problem as mixed-integer rows: jumps on the times only, a
    /// transition taken if the run is in its source and its guard holds (one of them if several).
    HybridMilp dynamics_encoding_milp(const HybridMilpProblem &problem,
                                      const HybridMilpOptions &options = {}) const;

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const HybridAutomaton &other, Tol tol = std::nullopt) const;


    // Simulation ----------------------------------------------------------------------------------

    /// Runs of the automaton: the flows recorded at the multiples of the time
    /// step, the jumps where a run leaves its invariant through a guard.
    Trajectory simulate(const HybridSimulationProblem &problem) const;

    /// Runs from num_samples random points of problem.initial_set in its start location, each with
    /// a constant random input of the one input set (if any), at the multiples of time_step.
    Trajectory simulate_random(const HybridReachProblem &problem, int64_t num_samples, Rng &rng,
                               double time_step = 0.01) const;


    // Reachability --------------------------------------------------------------------------------

    /// The reachable sets from problem.initial_set in problem.start_location up to t_final, the
    /// specifications checked on every set of a location where they are active.
    HybridReachSet reach(const HybridReachProblem &problem, const alg::HybridReach &alg,
                         const std::vector<HybridSpecification> &specs = {}) const;

    /// The same with the algorithm named `name` (cora::choices("HybridAutomaton.reach", "alg")) and
    /// its options by name.
    HybridReachSet reach(const HybridReachProblem &problem, std::string_view name,
                         const std::vector<HybridSpecification> &specs = {},
                         const Options &options = {}) const;

    /// The same for an algorithm of one's own, whose run(sys, problem, specs) computes the sets;
    /// the problem and the options are checked as for a built-in algorithm.
    HybridReachSet
    reach(const HybridReachProblem &problem,
          const alg::Algorithm<HybridReachSet(const HybridAutomaton &, const HybridReachProblem &,
                                              const std::vector<HybridSpecification> &)> &alg,
          const std::vector<HybridSpecification> &specs = {}) const;


    // Verification --------------------------------------------------------------------------------

    /// Whether the formula spec is shown to hold for every run of problem: the reachable sets by
    /// alg, model checked by `method` ("signals", and for one branch "rtl" or "incremental"),
    /// with half the time steps at most `refinements` times while it is not shown.
    bool verify(const HybridReachProblem &problem, const specification::Stl &spec,
                const alg::HybridReach &alg, const std::string &method = "signals",
                int64_t refinements = 0) const;


    // Conformance and identification --------------------------------------------------------------

    /// The automaton fit to trajectories: locations of the clusters of local
    /// affine models, invariants and guards from the observed switches and jumps.
    static HybridAutomaton identify(const Trajectory &trajectories,
                                    const alg::HybridIdentify &alg = {});

    /// The same with the algorithm named `name` (cora::choices("HybridAutomaton.identify", "alg"))
    /// and its options by name.
    static HybridAutomaton identify(const Trajectory &trajectories, std::string_view name,
                                    const Options &options = {});

    /// The same for an algorithm of one's own, whose run(trajectories) fits the automaton.
    static HybridAutomaton identify(const Trajectory &trajectories,
                                    const alg::Algorithm<HybridAutomaton(const Trajectory &)> &alg);
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
