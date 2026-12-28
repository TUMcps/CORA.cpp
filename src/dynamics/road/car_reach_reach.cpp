// car_reach_reach - the Markov chain of a car from reachable sets of its automaton
//
// Syntax:
//           MarkovChain chain = car_reach_reach(model);
//           MarkovChain chain = car_reach_reach(model, algorithm);
//
// Inputs:
//           model - the automaton of a car with its cells
//           algorithm - the reach algorithm; optional, default: alg::HybridStandard
//           parameters - the constants of the vehicle and of the cells
//
// Outputs:
//           chain - the transitions of every input
//           A - the chain and the interaction matrix of two cars
//
// See also: cora/dynamics/road/car_model.h
//
// References: none (the model of car_model.h)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/carReach_reach.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/road/private/priv_car.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The branches of all parts of a cell with their shares.
struct Branches {
    std::vector<ReachSet<>> sets;
    std::vector<double> weights;
};


// The Sets ----------------------------------------------------------------------------------------

/// The width that a set held at a velocity gets, towards the inside of the velocities.
constexpr double kHeldWidth = 1e-6; // NOLINT(tolerance): the width of CORA's guards

/// Z, widened in the velocity if it has none there, so that it has a volume.
CORA_FROM_NUMBERS Zonotope aux_widen(const Zonotope &Z, const CarParameters &p) {
    const Interval box = Z.interval();
    const double lo = box.infimum().data()[1], hi = box.supremum().data()[1];
    if (hi - lo >= kHeldWidth) {
        return Z;
    }
    const double half = 0.5 * (lo + hi < p.max_speed ? kHeldWidth : -kHeldWidth);
    return Z.plus(
        Zonotope(Tensor::from_data({0.0, half}, {2}), Tensor::from_data({0.0, half}, {1, 2})));
}

/// The zonotopes of a list of sets.
std::vector<Zonotope> aux_zonotopes(const std::vector<Set> &sets, const CarParameters &p) {
    std::vector<Zonotope> out;
    out.reserve(sets.size());
    for (const Set &S : sets) {
        out.push_back(aux_widen(S.is<Zonotope>() ? S.as<Zonotope>() : Zonotope(S->interval()), p));
    }
    return out;
}


// The Cells ---------------------------------------------------------------------------------------

/// The reach of the part [lo, hi] of the velocity of a cell, its branches weighted by the volume
/// of their last set times the share of the part.
CORA_FROM_NUMBERS void aux_reach_part(const CarModel &model, const CarCell &cell,
                                      const alg::HybridReach &algorithm, double lo, double hi,
                                      double share, Branches &out) {
    const Interval R0(Tensor::from_data({cell.lower[0], lo}, {2}),
                      Tensor::from_data({cell.upper[0], hi}, {2}));
    const Interval U(Tensor::from_data({cell.u_lower}, {1}),
                     Tensor::from_data({cell.u_upper}, {1}));
    const int64_t start =
        priv_start_location(model, 0.5 * (lo + hi), 0.5 * (cell.u_lower + cell.u_upper));
    // the runs of the part
    const HybridReachSet R = model.automaton.reach({.initial_set = Zonotope(R0),
                                                    .start_location = start,
                                                    .t_final = model.parameters.t_final,
                                                    .input_set = {Zonotope(U)}},
                                                   algorithm);
    double total = 0;
    std::vector<double> volumes;
    for (const ReachSet<Set> &branch : R.branches) {
        ReachSet<> converted{.time_interval = aux_zonotopes(branch.time_interval, model.parameters),
                             .time_point = aux_zonotopes(branch.time_point, model.parameters)};
        volumes.push_back(converted.time_point.back().volume().item());
        total += volumes.back();
        out.sets.push_back(std::move(converted));
    }
    for (const double v : volumes) {
        out.weights.push_back(share * v / total);
    }
}

/// The branches of a cell, cut at the velocities at which its start location changes.
Branches aux_reach(const CarModel &model, const CarCell &cell, const alg::HybridReach &algorithm) {
    const double lo = cell.lower[1], hi = cell.upper[1];
    const CarParameters &p = model.parameters;
    std::vector<double> bounds{lo};
    const bool accelerating = cell.u_lower + cell.u_upper > 0;
    for (const double speed : accelerating ? std::vector<double>{p.change_speed, p.limit_speed}
                                           : std::vector<double>{p.stop_speed}) {
        if (lo < speed && speed < hi) {
            bounds.push_back(speed);
        }
    }
    bounds.push_back(hi);
    Branches out;
    for (std::size_t k = 0; k + 1 < bounds.size(); ++k) {
        aux_reach_part(model, cell, algorithm, bounds[k], bounds[k + 1],
                       (bounds[k + 1] - bounds[k]) / (hi - lo), out);
    }
    return out;
}

/// The columns of every input and velocity from the reachable sets of its cell.
void aux_fill(MarkovChain &chain, const CarModel &model,
              const std::optional<alg::HybridReach> &algorithm) {
    const alg::HybridReach reach = algorithm.value_or(
        alg::HybridReach(alg::HybridStandard{.time_step = {model.parameters.time_step}}));
    for (const CarCell &cell : priv_car_cells(model)) {
        const Branches R = aux_reach(model, cell, reach);
        chain.build4road_reach(R.sets, cell.input, cell.state, R.weights);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovChain car_reach_reach(const CarModel &model,
                            const std::optional<alg::HybridReach> &algorithm) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_car(model.parameters);
    }

    // 1. a chain over the cells of the states, from every input and velocity
    MarkovChain chain(model.states);
    // 2. filled from the reachable sets
    aux_fill(chain, model, algorithm);
    return chain;
}

CarAbstraction start_car_reach_reach(const CarParameters &parameters) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_car(parameters);
    }

    // 1. the model and its chain
    const CarModel model = init_car(parameters);
    // 2. with the interaction of two cars
    return {car_reach_reach(model), interaction(model.states, model.inputs, parameters.t_final)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
