// example_spaceex_reach_01_bouncing_ball - reachability of a SpaceEx model
//
// spaceex2cora reads the xml file of a bouncing ball as a hybrid automaton and takes the initial
// set, the forbidden states and the time horizon from the cfg file; reach computes the reachable
// set over two bounces and checks the forbidden states on the way.
//
// Syntax:
//           build/examples/cpp/example_spaceex_reach_01_bouncing_ball
//
// Outputs:
//           the names of the model, the verdict, and the figure as an SVG file
//
// See also: example_nonlinear_reach_01_van_der_pol, the Python example of the same name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/sets/zonotope/zonotope.h"

#include <iostream>
#include <string>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::plotting;


// ===========================================  MAIN  =========================================== //

int main() {
    // System Dynamics -------------------------------------------------------------------------

    // the parallel components of the model; this one has a single one, a HybridAutomaton
    const std::string path = std::string(CORACPP_SPACEEX_DATA) + "/bouncing_ball";
    const SpaceExModel model = spaceex2cora(path + ".xml", true, "", path + ".cfg");
    const auto &ball = std::get<HybridAutomaton>(model.system);

    std::cout << "model " << model.name << " with the states";
    for (const std::string &name : model.states) {
        std::cout << " " << name;
    }
    std::cout << "\n";


    // Parameters ------------------------------------------------------------------------------

    // the initial set and the time horizon of the cfg file
    const Zonotope R0(*model.initial_set);
    const HybridReachProblem problem{.initial_set = R0,
                                     .start_location = model.start_locations.front(),
                                     .t_final = *model.t_final};


    // Reachability Analysis -------------------------------------------------------------------

    alg::HybridStandard settings;
    settings.time_step = {*model.sampling_time};
    const HybridReachSet R = ball.reach(problem, settings, model.specs);

    std::cout << R.branches.size() << " visits of a location, the forbidden states are "
              << (R.verified ? "not reached" : "possibly reached") << "\n";


    // Visualization ---------------------------------------------------------------------------

    use_cora_colors("CORA:contDynamics");
    for (const auto &branch : R.branches) {
        plot(branch, {.label = "reachable set"});
    }
    plot(R0, {.label = "initial set"});
    figure().title = "bouncing ball";
    figure().legend();
    figure().save("example_spaceex_reach_01_bouncing_ball.svg");

    // example completed
    return R.verified ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
