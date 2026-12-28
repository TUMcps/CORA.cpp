// example_car_reach_01 - the Markov chain of a car, from its hybrid automaton
//
// A car accelerates, is held at the speed limit, brakes and stands: five locations. The
// transitions of the cells of position and velocity are estimated once by runs and once by
// reachable sets; the chain then gives the probability of the positions after 3 s.
//
// Syntax:
//           build/examples/cpp/example_car_reach_01
//
// Outputs:
//           the probability of the positions at the end by both chains
//
// See also: example_markov_chain_01, the Python example of the same name

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <iostream>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    // 12 cells of 5 m and velocities in 5 cells, two inputs
    CarParameters p;
    p.position_segments = 12;
    p.velocity_segments = 5;
    p.input_segments = 2;


    // The Markov Chains -----------------------------------------------------------------------

    const CarAbstraction runs = start_car_reach(p), sets = start_car_reach_reach(p);


    // Simulation ------------------------------------------------------------------------------

    // the car starts between 0 and 5 m with 4 to 8 m/s and tends to neither input
    const Interval X0(Tensor({0.0, 4.0}), Tensor({5.0, 8.0}));
    for (const CarAbstraction *A : {&runs, &sets}) {
        const MarkovDistributions P =
            A->chain.simulate({.initial_probability = A->chain.initial_probability(X0),
                               .initial_inputs = Tensor({0.5, 0.5}),
                               .steps = 6});
        std::cout << "positions after 3 s: " << A->chain.marginal(P.time_point.back(), 0) << "\n";
    }

    // example completed
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
