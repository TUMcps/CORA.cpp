// test_parallel_hybrid_automaton_simulate_random - random runs of hybrid automata
//
// The random runs of the thermostats (fixed seed) visit the tuples the dynamics reach in time; a
// hybrid automaton draws its runs alike.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/simulateRandom.m
// CORA: hybridDynamics/@hybridAutomaton/simulateRandom.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/simulateRandom.m
// PROPERTY: hybridDynamics/@hybridAutomaton/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <cstddef>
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

/// The runs of the thermostats and of the flat automaton.
void random_runs() {
    const Zonotope R0(vec({1.8, 2.8}), Tensor::from_data({0.05, 0.0, 0.0, 0.05}, {2, 2}));
    const Zonotope U(vec({0.2}), Tensor::from_data({0.05}, {1, 1}));
    Rng rng(31);
    const Trajectory T = test::thermostats().simulate_random(
        {.initial_set = R0, .start_locations = {0, 0}, .t_final = 2.5, .input_set = U}, 20, rng,
        0.05);
    std::vector<bool> seen(4, false);
    for (const double l : T.locations()->data()) {
        seen[std::size_t(l)] = true;
    }
    // B switches off first (at t = 0.1), then A, and A back on (t = 0.85) while B stays off
    check(T.x()->shape()[0] == 20 && seen[0] && !seen[1] && seen[2] && seen[3],
          "simulateRandom: the runs visit the tuples (on, on), (on, off), (off, off)");
    Rng rng2(32);
    const Trajectory Tf = test::flat().simulate_random(
        {.initial_set = R0, .t_final = 1.0, .input_set = {U}}, 5, rng2, 0.05);
    check(Tf.x()->shape()[0] == 5, "simulateRandom: the runs of a hybrid automaton");
}


/// No initial set is refused; with the checks off the same seed gives the same runs.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    const ParallelReachProblem p{
        .initial_set = Zonotope(vec({1.5, 2.0}), Tensor::from_data({0.05, 0, 0, 0.05}, {2, 2})),
        .start_locations = {0, 0},
        .t_final = 1.0,
        .input_set = Zonotope(vec({0.2}), Tensor::from_data({0.05}, {1, 1}))};
    Rng rng(5);
    check(test::raises(
              [&] { P.simulate_random({.start_locations = {0, 0}, .t_final = 1.0}, 3, rng); },
              Error::wrong_value),
          "simulateRandom: no initial set");
    Rng r1(6), r2(6);
    const Tensor x = *P.simulate_random(p, 3, r1).x();
    ChecksScope off(false);
    check(close(*P.simulate_random(p, 3, r2).x(), x, 0),
          "simulateRandom: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    random_runs();
    checks();
    return test::finish("parallel hybrid automaton: simulateRandom");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
