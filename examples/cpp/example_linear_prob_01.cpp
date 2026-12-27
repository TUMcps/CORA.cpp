// example_linear_prob_01 - the laws of a linear system driven by white noise
//
// A spiral with uncertain initial means, a bounded input and white noise: reach computes the laws
// of the states as probabilistic zonotopes, random runs show them, and the figure shades their
// density.
//
// Syntax:
//           build/examples/cpp/example_linear_prob_01
//
// Outputs:
//           the confidence set at the end, the share of the runs in it, and a figure
//
// See also: example_linear_reach_01_5dim, the Python example of the same name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: examples/contDynamics/linProbSys/example_linProbSys_reach_01_2dim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <iostream>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    // means in a box around (3, 3), the standard deviation 0.7, confidence sets of 3 sigma
    const ProbZonotope X0(Zonotope(Tensor({3.0, 3.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}})),
                          Tensor({{0.7, 0.0}, {0.0, 0.7}}), 3);
    const Zonotope inputs(Tensor({0.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));


    // System ----------------------------------------------------------------------------------

    const LinProbSys sys(Tensor({{-1.0, -4.0}, {4.0, -1.0}}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                         Tensor({{0.7, 0.0}, {0.0, 0.7}}));


    // Reachability Analysis -------------------------------------------------------------------

    const ReachProblem<ProbZonotope> problem{
        .initial_set = X0, .input_set = inputs, .t_final = 2.5};
    const ReachSet<ProbZonotope> R = sys.reach(problem, alg::ProbStandard{.time_step = 0.05});
    const Interval last = R.time_point.back().interval();
    std::cout << "confidence set at the end: " << last << "\n";


    // Simulation ------------------------------------------------------------------------------

    // the share of 1000 random runs that end in the confidence set
    const int64_t runs = 1000;
    const Trajectory T_runs = sys.simulate_random(problem, runs);
    const Tensor ends = T_runs.points_at(T_runs.num_steps() - 1);
    int64_t inside = 0;
    for (int64_t i = 0; i < runs; ++i) {
        inside += last.contains(ends.slice(0, i, i + 1).squeeze(0)) ? 1 : 0;
    }
    std::cout << inside << " of " << runs << " runs end in it\n";


    // Visualization ---------------------------------------------------------------------------

    plotting::Figure fig;
    plotting::plot_density(fig, R, {0, 1}, {.label = "density"});
    fig.save("example_linear_prob_01.svg");

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
