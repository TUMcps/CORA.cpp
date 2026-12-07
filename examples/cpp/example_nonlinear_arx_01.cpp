// example_nonlinear_arx_01 - a nonlinear ARX model: identified from data, its reachable outputs
//
// A nonlinear ARX model of order 2 (CORA's example of a single output) produces noisy runs; the
// model y(k) = Theta phi(window, inputs) is identified with quadratic templates by "dmd" and "opt";
// the reachable outputs of the fit from an uncertain start under an input set are computed (each
// step linearized, the Lagrange remainder added) and checked against runs of the true model. With
// --long there are more runs and samples.
//
// Syntax:
//           build/examples/cpp/example_nonlinear_arx_01 [--long]
//
// Outputs:
//           the errors of the fits, the size of the sets, the share of runs inside
//
// See also: example_linear_arx_01, example_nonlinear_sys_dt_identify_01

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const bool long_run = argc > 1 && std::string(argv[1]) == "--long";
    const int64_t M = long_run ? 50 : 10, K = 30, samples = long_run ? 2000 : 200;
    Rng rng(0);


    // System Dynamics -------------------------------------------------------------------------

    // y(k) = 0.6 y(k-1) - 0.2 y(k-2) + 0.1 y(k-1)^2 + 0.5 u(k) + 0.1 u(k-1) y(k-2)
    const NonlinearARX truth(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.6 * y[1] - 0.2 * y[0] + 0.1 * y[1] * y[1] + 0.5 * u[2] +
                                     0.1 * u[1] * y[0]};
        },
        1, 1, 2, 0.1);


    // Data ------------------------------------------------------------------------------------

    const Zonotope box(Tensor::zeros({1}), Tensor::eye(1));
    const Tensor y0 = box.rand_point(M * 2, rng).reshape(Shape{M, 2, 1});
    const Tensor u = box.rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Tensor y = *truth.simulate(y0, double(K - 1) * 0.1, u).y();
    const Tensor noise = Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 1e-3)
                             .rand_point(M * K, rng)
                             .reshape(Shape{M, 1, K, 1});
    const Trajectory data(u, std::nullopt, y + noise, {}, 0.1);


    // Identification --------------------------------------------------------------------------

    const IdentifyBasis quad{.kind = "quad", .input_affine = false};
    const NonlinearARX dmd = NonlinearARX::identify(data, alg::Dmd{}, 2, quad);
    const NonlinearARX opt = NonlinearARX::identify(data, alg::SimulationFit{}, 2, quad);
    const Tensor w = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(100, rng);
    const Tensor v = Zonotope(Tensor::zeros({3}), Tensor::eye(3)).rand_point(100, rng);
    for (const auto &[name, fit] : {std::pair{"dmd", &dmd}, std::pair{"opt", &opt}}) {
        std::cout << name << ": largest error of f "
                  << (fit->next_output(w, v) - truth.next_output(w, v)).abs().max().item() << "\n";
    }


    // Reachability ----------------------------------------------------------------------------

    const Zonotope Y0(Tensor({0.5, -0.2}), Tensor::eye(2) * 0.05);
    const Zonotope U(Tensor::zeros({1}), Tensor::eye(1) * 0.1);
    const ReachProblem<> problem{.initial_set = Y0, .input_set = U, .t_final = 1.0};
    const ReachSet<> R = opt.reach(problem, alg::DiscreteLinearization{});
    std::cout << "the last output set: radius "
              << R.time_point.back().generators().abs().sum().item() << "\n";
    // runs of the true model from the initial set under inputs from U
    const Tensor ys = *truth
                           .simulate(Y0.rand_point(samples, rng).reshape(Shape{samples, 2, 1}), 1.0,
                                     U.rand_point(samples * 11, rng).reshape(Shape{samples, 11, 1}))
                           .y();
    const Tensor last = ys.slice(2, 10, 11).reshape(Shape{samples, 1});
    const Tensor inside = R.time_point.back().contains(last, "exact", 1e-6).tensor();
    std::cout << "runs of the true model in the last set: " << inside.sum().item() << " of "
              << samples << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
