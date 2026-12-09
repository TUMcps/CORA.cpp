// example_nonlinear_sys_dt_identify_01 - identification of nonlinear systems
//
// Short runs of CORA's discrete-time example (with noise) and of the van der Pol oscillator;
// identify fits x+ = Theta phi(x) with the trigonometric templates by "dmd", "opt", "sparse"
// (SINDy) and "nested" (the truth is not in their span), and x' = Theta phi(x) of the oscillator by
// "opt"; the fits are compared with the truth at the states of fresh runs. With --long the runs are
// longer and there are more.
//
// Syntax:
//           build/examples/cpp/example_nonlinear_sys_dt_identify_01 [--long]
//
// Outputs:
//           the largest one-step error of each fit on fresh runs, the time of each fit
//
// See also: example_linear_sys_dt_identify_01, example_linear_arx_01

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const bool long_run = argc > 1 && std::string(argv[1]) == "--long";
    // many short runs cover the interval; long runs would settle on the slow manifold
    const int64_t M = long_run ? 400 : 100, K = long_run ? 6 : 4;
    Rng rng(0);


    // System Dynamics -------------------------------------------------------------------------

    // CORA's example: x+ = (0.99 x1 + 0.2 x2, -0.1 x1 + 0.5 x2 / (1 + x2^2)), dt = 1
    const NonlinearSysDT truth(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{0.99 * x[0] + 0.2 * x[1],
                                     -0.1 * x[0] + 0.5 * x[1] / (1.0 + x[1] * x[1])};
        },
        2, 1.0);


    // Data ------------------------------------------------------------------------------------

    const Zonotope box(Tensor::zeros({2}), Tensor::eye(2) * 3.0);
    const Trajectory run =
        truth.simulate({.initial_state = box.rand_point(M, rng), .t_final = double(K - 1)});
    const Tensor noise = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 1e-4)
                             .rand_point(M * K, rng)
                             .reshape(Shape{M, 1, K, 2});
    const Trajectory data(std::nullopt, *run.x() + noise, std::nullopt, {}, 1.0);


    // Identification and Evaluation -----------------------------------------------------------

    // the states of fresh runs from the same interval
    const Trajectory fresh =
        truth.simulate({.initial_state = box.rand_point(20, rng), .t_final = double(K - 1)});
    const Tensor points = fresh.x()->reshape(Shape{20 * K, 2});
    const auto report = [&](const std::string &name, const alg::NonlinearIdentify &a) {
        const auto start = std::chrono::steady_clock::now();
        const NonlinearSysDT fit = NonlinearSysDT::identify(data, a);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double error = (fit.next_state(points) - truth.next_state(points)).abs().max().item();
        std::cout << name << ": largest one-step error " << error << " (" << seconds << " s)\n";
    };
    report("dmd", alg::Dmd{});
    report("opt", alg::SimulationFit{});
    report("sparse", alg::Sparse{.threshold = 1e-3});
    report("nested", alg::Nested{});

    // a continuous system: the van der Pol oscillator, sampled every 0.05
    const NonlinearSys vdp(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{x[1], (1.0 - x[0] * x[0]) * x[1] - x[0]};
        },
        2);
    const SimulationProblem p{box.rand_point(10, rng) * 0.7, std::nullopt, 2.0};
    const std::vector<Tensor> xs =
        vdp.simulate(p, alg::RungeKutta4{.time_step = 0.05, .max_step = 0.005}).points();
    const Trajectory cont(std::nullopt, Tensor::stack(xs, 1).expand_dims(1), std::nullopt, {},
                          0.05);
    // templates of the terms of the oscillator
    const IdentifyBasis cubic{.phi = [](const std::vector<Expr> &x, const std::vector<Expr> &) {
        return std::vector<Expr>{x[0], x[1], x[0] * x[0] * x[1], Expr(1.0)};
    }};
    const NonlinearSys fit = NonlinearSys::identify(cont, alg::SimulationFit{}, cubic);
    const Tensor at = box.rand_point(200, rng) * 0.5;
    const Tensor f = fit.dynamics(at), g = vdp.dynamics(at);
    std::cout << "van der Pol, opt: largest error of f " << (f - g).abs().max().item() << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
