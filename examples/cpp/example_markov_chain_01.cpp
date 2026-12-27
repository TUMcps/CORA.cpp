// example_markov_chain_01 - a Markov chain of a car on a road
//
// The position and the velocity of a car are abstracted to cells, braking and accelerating to two
// inputs. The transitions are built once by runs and once by reachable sets; the chain then gives
// the probability of the positions over time, while the inputs change at random.
//
// Syntax:
//           build/examples/cpp/example_markov_chain_01
//
// Outputs:
//           the probability of the positions at the end by both chains, and a figure
//
// See also: example_linear_prob_01, the Python example of the same name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's example needs the files of its car models

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    // cells of 5 m and 2 m/s, a step of 0.5 s, and the accelerations of the two inputs
    const Partition field(Tensor({{0.0, 60.0}, {0.0, 10.0}}), {12, 5});
    const std::vector<Interval> inputs{{Tensor({-2.0}), Tensor({0.0})},
                                       {Tensor({0.0}), Tensor({2.0})}};
    const double step = 0.5;


    // System ----------------------------------------------------------------------------------

    const LinearSys car(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor({{0.0}, {1.0}}));


    // The Markov Chains -----------------------------------------------------------------------

    MarkovChain by_runs(field), by_sets(field);
    const std::vector<Zonotope> cells = field.cell_zonotopes();
    for (int64_t u = 0; u < 2; ++u) {
        const Zonotope U(inputs[std::size_t(u)]);
        for (std::size_t c = 0; c < cells.size(); ++c) {
            const ReachProblem<> problem{.initial_set = cells[c], .input_set = U, .t_final = step};
            by_sets.build_reach({car.reach(problem, alg::Standard{.time_step = step / 5})}, u,
                                int64_t(c));
            // 100 runs with their states at five times of the step
            const Trajectory runs =
                car.simulate_random(problem, alg::Exact{.time_step = step / 5}, 100);
            by_runs.build(runs.points_at(5), Tensor::concat(runs.points(), 0), u, int64_t(c));
        }
    }


    // Simulation ------------------------------------------------------------------------------

    // the car starts between 0 and 10 m with 4 to 6 m/s and tends to neither input
    const Interval X0(Tensor({0.0, 4.0}), Tensor({10.0, 6.0}));
    const MarkovProblem problem{.initial_probability = by_sets.initial_probability(X0),
                                .initial_inputs = Tensor({0.5, 0.5}),
                                .steps = 6};
    const Tensor sets = by_sets.simulate(problem).time_point.back();
    std::cout << "positions after 3 s, by sets: " << by_sets.marginal(sets, 0) << "\n";
    const Tensor runs = by_runs.simulate(problem).time_point.back();
    std::cout << "positions after 3 s, by runs: " << by_runs.marginal(runs, 0) << "\n";


    // Visualization ---------------------------------------------------------------------------

    plotting::Figure fig;
    plotting::plot_probability(fig, by_sets, sets, {0, 1}, {.color = "CORA:blue"});
    plotting::plot(fig, field, {0, 1}, {.filled = false});
    fig.save("example_markov_chain_01.svg");

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
