// example_linear_conformal_01_pendulum - a linear model of a nonlinear system with a conformal
//
// guarantee
//
// Noisy trajectories of a damped pendulum start in a known set. The linearization at the origin is
// the model, and its reachable set misses trajectories where the pendulum is nonlinear. Split
// conformal prediction repairs that from held-out calibration trajectories: the score of a
// trajectory is how far it leaves the reachable intervals at its worst time, and enlarging the
// intervals by the (1 - alpha) quantile of the scores makes a new trajectory stay inside with
// probability at least 1 - alpha, whatever the error of the model is, as long as trajectories are
// exchangeable.
//
// Syntax:
//           build/examples/cpp/example_linear_conformal_01_pendulum
//
// Outputs:
//           the conformal radius, the coverage on test trajectories, and the figure as an SVG file
//
// See also: example_linear_learn_02_conformal of the Python examples (which learns the model)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using namespace cora::plotting;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    const double time_step = 0.1, t_final = 3.0;
    const Zonotope X0(Tensor({1.2, 0.0}), Tensor({{0.2, 0.0}, {0.0, 0.2}}));
    const double alpha = 0.1;  // the miss rate: coverage of at least 1 - alpha is guaranteed
    const double noise = 0.01; // standard deviation of the measurement noise


    // Ground Truth and Model ------------------------------------------------------------------

    // the damped pendulum: the angle and the angular velocity
    const NonlinearSys pendulum(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -sin(x[0]) - 0.2 * x[1]}; },
        2);

    // the model: the pendulum linearized at the origin
    const LinearSys model(Tensor({{0.0, 1.0}, {-1.0, -0.2}}));
    const ReachSet<> R = model.reach({.initial_set = X0, .t_final = t_final},
                                     alg::Standard{.time_step = time_step, .taylor_terms = 6});


    // Conformal Prediction --------------------------------------------------------------------

    // noisy trajectories from random points of X0: time k holds the count x 2 points
    const auto measure = [&](int64_t count, uint64_t seed) {
        cora::Rng rng(seed);
        std::vector<Tensor> trajectories =
            pendulum
                .simulate({.initial_state = X0.rand_point(count, rng), .t_final = t_final},
                          alg::RungeKutta4{.time_step = time_step})
                .points();
        std::vector<double> jitter(2 * count);
        for (Tensor &x : trajectories) {
            rng.normal(jitter.data(), jitter.size(), noise);
            x = x + Tensor::from_data(jitter, {count, 2});
        }
        return trajectories;
    };

    // how far every trajectory leaves the reachable intervals at its worst time
    const auto scores = [&](const std::vector<Tensor> &trajectories) {
        const int64_t count = trajectories[0].shape()[0];
        std::vector<double> worst(count, 0.0);
        for (std::size_t k = 0; k < trajectories.size(); ++k) {
            const Interval box = R.time_point[k].interval();
            const std::vector<double> lo = box.inf().data(), hi = box.sup().data(),
                                      x = trajectories[k].data();
            for (int64_t i = 0; i < 2; ++i) {
                for (int64_t j = 0; j < count; ++j) {
                    worst[j] = std::max({worst[j], lo[i] - x[j * 2 + i], x[j * 2 + i] - hi[i]});
                }
            }
        }
        return worst;
    };

    // the ceil((n + 1) (1 - alpha))-th smallest calibration score
    std::vector<double> calibration = scores(measure(200, 2));
    std::sort(calibration.begin(), calibration.end());
    const std::size_t rank = std::min<std::size_t>(
        calibration.size(),
        static_cast<std::size_t>(std::ceil((calibration.size() + 1) * (1 - alpha))));
    const double radius = calibration[rank - 1];


    // Evaluation ------------------------------------------------------------------------------

    const std::vector<double> test = scores(measure(1000, 3));
    const auto coverage = [&](double r) {
        return double(std::count_if(test.begin(), test.end(), [r](double s) { return s <= r; })) /
               test.size();
    };
    std::cout << "conformal radius: " << radius << "\n";
    std::cout << "coverage of the reachable set alone: " << coverage(0.0) << "\n";
    // the guarantee is on average over calibration sets: one set of 200 varies by about +-0.02
    std::cout << "coverage with the conformal radius: " << coverage(radius) << " (target "
              << 1 - alpha << ")\n";


    // Visualization ---------------------------------------------------------------------------

    use_cora_colors("CORA:contDynamics");
    cora::Rng rng(4);
    plot(R, {.label = "reachable set of the linear model"});
    for (std::size_t k = 0; k < R.time_point.size(); ++k) {
        const Interval box = R.time_point[k].interval();
        const Tensor margin = Tensor::from_data({radius, radius}, {2});
        plot(Interval(box.inf() - margin, box.sup() + margin),
             {.label = k == 0 ? "enlarged by the conformal radius" : "",
              .color = "CORA:red",
              .filled = false});
    }
    plot(X0, {.label = "initial set"});
    plot(pendulum.simulate_random({.initial_set = X0, .t_final = t_final},
                                  alg::RungeKutta4{.time_step = time_step}, 30, rng),
         {0, 1}, {.label = "pendulum trajectories"});
    figure().title = "conformal prediction";
    figure().legend();
    figure().save("example_linear_conformal_01_pendulum.svg");
    std::cout << "figure written to example_linear_conformal_01_pendulum.svg\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
