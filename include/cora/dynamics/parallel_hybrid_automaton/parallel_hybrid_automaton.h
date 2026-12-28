// parallel_hybrid_automaton - the class of hybrid automata that run in parallel
//
//           x = (x_1, ..., x_k),   x_i' = f_i,l_i(x_i, u_i) in (l_1, ..., l_k),   u_i bound
//
// Components (hybrid automata) run side by side on consecutive blocks of the joint state; an input
// of a component is a global input or an output of another component (InputBind). A location of
// the automaton is a tuple of locations, one per component, numbered by location_index (component
// 0 counts fastest). Its location product has the merged flow, the intersection of the lifted
// invariants and the merged transitions: a transition without label jumps alone, those of one
// label jump together if every component that knows the label has one in its location. reach and
// simulate build the products when they reach them and run the machinery of HybridAutomaton on
// them.
//
// Syntax:
//           ParallelHybridAutomaton PHA(name, components, input_binds);
//
// Inputs:
//           name - the name of the automaton, any string
//           components - the hybrid automata
//           input_binds - per component, the bind of each of its inputs (InputBind)
//
// Outputs:
//           PHA - the parallel hybrid automaton
//
// See also: HybridAutomaton, InputBind, Transition::synchronize

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics {
// Problems ----------------------------------------------------------------------------------------

/// What reach of a parallel hybrid automaton is asked.
struct ParallelReachProblem {
    std::optional<sets::Zonotope> initial_set = std::nullopt; ///< the initial joint state
    /// Instead of initial_set: a polynomial zonotope (for flows that need one).
    std::optional<sets::PolyZonotope> initial_poly_set = std::nullopt;
    std::vector<int64_t> start_locations = {}; ///< the location of each component, 0-based
    double t_start = 0;                        ///< the start time
    double t_final = 0;                        ///< the time horizon, after t_start
    /// The set of the global inputs; none without global inputs.
    std::optional<sets::Zonotope> input_set = std::nullopt;
    /// Location tuples where the analysis stops: jumps into them are not followed.
    std::vector<std::vector<int64_t>> final_locations = {};

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("initial_set", &ParallelReachProblem::initial_set),
                               field("initial_poly_set", &ParallelReachProblem::initial_poly_set),
                               field("start_locations", &ParallelReachProblem::start_locations),
                               field("t_start", &ParallelReachProblem::t_start),
                               field("t_final", &ParallelReachProblem::t_final),
                               field("input_set", &ParallelReachProblem::input_set),
                               field("final_locations", &ParallelReachProblem::final_locations));
    }
};

/// What simulate of a parallel hybrid automaton is asked: runs from initial_state (n) or (M, n)
/// in the locations start_locations, under the global input (m), (K, m) or (M, K, m).
struct ParallelSimulationProblem {
    /// The initial joint state.
    Tensor initial_state;
    std::vector<int64_t> start_locations = {}; ///< the location of each component, 0-based
    /// The start time of the simulation.
    double t_start = 0;
    /// The final time of the simulation.
    double t_final = 0;
    /// The global input: constant (m), or one per step (K, m) or (M, K, m).
    std::optional<Tensor> input = std::nullopt;
    double time_step = 0.01; ///< the points of the runs and the steps of the inputs
};

/// The merged flow of a location tuple: the system and its constant offset (linear flows only).
struct MergedFlow {
    /// The merged system: linear if every component's flow is, else nonlinear.
    Flow flow;
    /// The offset c of a linear flow; none for a nonlinear one.
    std::optional<Tensor> c;
};


// The Automaton -----------------------------------------------------------------------------------

/// Hybrid automata that run in parallel, their inputs bound to global inputs or each other.
class ParallelHybridAutomaton {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::string name_;                                ///< the name of the automaton
    std::vector<HybridAutomaton> components_;         ///< the components
    std::vector<std::vector<InputBind>> input_binds_; ///< per component, the source of each input
    std::vector<std::vector<int64_t>> state_binds_; ///< per component, its states in the joint one

  public:
    // Construction --------------------------------------------------------------------------------

    /// The automaton of the components with the binds of their inputs; the states of component i
    /// follow those of component i - 1.
    ParallelHybridAutomaton(std::string name, std::vector<HybridAutomaton> components,
                            std::vector<std::vector<InputBind>> input_binds);


    // Basic ---------------------------------------------------------------------------------------

    /// The name of the automaton.
    const std::string &name() const noexcept { return name_; }

    /// The components.
    const std::vector<HybridAutomaton> &components() const noexcept { return components_; }

    /// Per component, the source of each of its inputs.
    const std::vector<std::vector<InputBind>> &input_binds() const noexcept { return input_binds_; }

    /// Per component, the indices of its states in the joint state.
    const std::vector<std::vector<int64_t>> &state_binds() const noexcept { return state_binds_; }

    /// The number of joint states.
    int64_t dim() const;

    /// The number of global inputs: the largest global input bound plus one.
    int64_t input_dim() const;

    /// The number of location tuples: the product of the numbers of locations.
    int64_t number_of_locations() const;


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const ParallelHybridAutomaton &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const ParallelHybridAutomaton &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The record of display, repr and to_json, see the file display.cpp.
    Record record() const;

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const ParallelHybridAutomaton &other, Tol tol = std::nullopt) const;

    /// The index of a location tuple (component 0 counts fastest).
    int64_t location_index(const std::vector<int64_t> &locations) const;

    /// The location of a location tuple: merged flow, invariant and transitions, whose targets are
    /// location indices.
    Location location_product(const std::vector<int64_t> &locations) const;

    /// The location tuple of an index.
    std::vector<int64_t> location_tuple(int64_t index) const;

    /// The flow of the joint state in a location tuple, the inputs bound.
    MergedFlow merge_flows(const std::vector<int64_t> &locations) const;

    /// The invariant of the joint state: the lifted invariants intersected.
    Region merge_invariants(const std::vector<int64_t> &locations) const;

    /// The transitions of the joint state, targets location indices: those without label alone,
    /// those of one label together.
    std::vector<Transition> merge_transition_sets(const std::vector<int64_t> &locations) const;


    // Simulation ----------------------------------------------------------------------------------

    /// Runs of the automaton through the location products; the location of every point is a
    /// location index.
    Trajectory simulate(const ParallelSimulationProblem &problem) const;

    /// Runs from num_samples random points of initial_set, each with a constant random input of
    /// input_set, at the multiples of time_step.
    Trajectory simulate_random(const ParallelReachProblem &problem, int64_t num_samples, Rng &rng,
                               double time_step = 0.01) const;


    // Reachability --------------------------------------------------------------------------------

    /// The reachable sets from initial_set in start_locations up to t_final: the branches of the
    /// location products (their locations are location indices), as HybridAutomaton::reach; the
    /// specifications name location indices.
    HybridReachSet reach(const ParallelReachProblem &problem, const alg::HybridReach &alg,
                         const std::vector<HybridSpecification> &specs = {}) const;


    // Verification --------------------------------------------------------------------------------

    /// Whether the formula spec is shown to hold for every run of problem, as
    /// HybridAutomaton::verify.
    bool verify(const ParallelReachProblem &problem, const specification::Stl &spec,
                const alg::HybridReach &alg, const std::string &method = "signals",
                int64_t refinements = 0) const;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
