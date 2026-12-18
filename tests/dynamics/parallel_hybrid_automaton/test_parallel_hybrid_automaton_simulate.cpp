// test_parallel_hybrid_automaton_simulate - runs of a parallel hybrid automaton
//
// The runs of the thermostats are those of the flat automaton built by hand, location by location.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/simulate.m
// CORA: hybridDynamics/@location/simulate.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/simulate.m
// PROPERTY: hybridDynamics/@location/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The same runs as the flat automaton.
void runs_equal_flat() {
    Rng rng(4);
    // random start states in the start tuple (x in [1, 2], y in [1.5, 3])
    std::vector<double> starts;
    for (int k = 0; k < 4; ++k) {
        starts.push_back(rng.uniform(1, 1.0, 2.0)[0]);
        starts.push_back(rng.uniform(1, 1.5, 3.0)[0]);
    }
    const Tensor x0 = Tensor::from_data(starts, {4, 2});
    const Trajectory tp = test::thermostats().simulate(
        {.initial_state = x0, .start_locations = {0, 0}, .t_final = 3.0, .input = vec({0.2})});
    const Trajectory tf =
        test::flat().simulate({.initial_state = x0, .t_final = 3.0, .input = vec({0.2})});
    check(close(*tp.x(), *tf.x(), 1e-12) && close(*tp.locations(), *tf.locations(), 0),
          "simulate: the runs of the flat automaton");
}


/// A start state of another dimension is refused; with the checks off a valid run is the same.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(test::raises(
              [&] {
                  P.simulate(
                      {.initial_state = vec({1.0}), .start_locations = {0, 0}, .t_final = 1.0});
              },
              Error::dimension_mismatch),
          "simulate: a start state of another dimension");
    const ParallelSimulationProblem p{.initial_state = vec({1.5, 2.0}),
                                      .start_locations = {0, 0},
                                      .t_final = 1.0,
                                      .input = vec({0.2})};
    const Tensor x = *P.simulate(p).x();
    ChecksScope off(false);
    check(close(*P.simulate(p).x(), x, 0), "simulate: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    runs_equal_flat();
    checks();
    return test::finish("parallel hybrid automaton: simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
