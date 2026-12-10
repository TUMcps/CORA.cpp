// example_plot_zoom_01_inset - a reachable set over time with a zoomed inset of its end
//
// The first state of a damped oscillator over time. Its reachable set shrinks towards zero, so a
// zoom into the last seconds shows what the full view cannot: a thin rectangle in the axes marks
// the region, two lines join it to the inset in the lower right corner, and the inset draws the
// same layers within the limits of the region. SVG and TikZ draw the inset as well.
//
// Syntax:
//           build/examples/cpp/example_plot_zoom_01_inset
//
// Outputs:
//           example_plot_zoom_01_inset.svg and example_plot_zoom_01_inset.tikz
//
// See also: example_plot_zoom_01_inset of the Python examples, example_plot_reach_01_over_time

// Authors:       Claude Sonnet 5.5
// Written:       10-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <iostream>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::plotting;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    const double t_final = 10, time_step = 0.1;
    const Zonotope X0(Tensor({1, 0}), Tensor({{0.1, 0}, {0, 0.1}}));
    const LinearSys sys(Tensor({{-0.5, 1}, {-1, -0.5}}));


    // Reachability Analysis -------------------------------------------------------------------

    const ReachSet<> R = sys.reach({.initial_set = X0, .t_final = t_final},
                                   alg::Standard{.time_step = time_step, .taylor_terms = 6});
    cora::Rng rng(0);
    const std::vector<Tensor> x = sys.simulate_random({.initial_set = X0, .t_final = t_final},
                                                      alg::Exact{.time_step = time_step}, 10, rng)
                                      .points();


    // Visualization ---------------------------------------------------------------------------

    // The first state over time, as in example_plot_reach_01_over_time.
    use_cora_colors("CORA:contDynamics");
    Figure f;
    plot_over_time(f, R, 0, {.label = "reachable set"});
    plot_over_time(f, x, 0, time_step, {.label = "simulations"});
    f.xlabel = "$t$";
    f.ylabel = "$x_1$";
    f.legend();
    f.ylim = std::array<double, 2>{-1.0, 1.2};

    // The zoom: the last seconds, where the set is thin. The inset keeps off the legend.
    f.zoom({.x = {7, 10}, .y = {-0.04, 0.04}, .at = Corner::lower_right});
    f.save("example_plot_zoom_01_inset.svg");
    f.save_tikz("example_plot_zoom_01_inset.tikz");
    std::cout << "steps: " << R.time_interval.size() << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
