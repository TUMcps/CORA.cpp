// example_linear_arx_01 - a linear ARX model: from a state-space system, from data, its reach sets
//
// A two-mass system with an input, disturbances and noise is converted to the equivalent ARX model
// of the input [u; w; v] (observer form, the least order); a model of the same order is identified
// from noisy runs of the outputs; the exact output sets of the identified model under the input
// set are computed, and the share of measured outputs they hold is reported. With --long there are
// more runs and a longer horizon.
//
// Syntax:
//           build/examples/cpp/example_linear_arx_01 [--long]
//
// Outputs:
//           the order of the model, the errors of the fits, the size of the sets, the coverage
//
// See also: example_nonlinear_arx_01, example_arx_identify_02_gpu

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const bool long_run = argc > 1 && std::string(argv[1]) == "--long";
    const int64_t M = long_run ? 200 : 20, K = long_run ? 80 : 30;
    Rng rng(0);


    // System Dynamics -------------------------------------------------------------------------

    // two masses on springs, the position of the first one measured, sampled every 0.1
    const Tensor A({{0.98, 0.1, 0.01, 0.0},
                    {-0.4, 0.85, 0.2, 0.01},
                    {0.01, 0.0, 0.98, 0.1},
                    {0.2, 0.01, -0.4, 0.85}});
    const LinearSysDT sys(A, Tensor({{0.0}, {0.1}, {0.0}, {0.0}}), std::nullopt,
                          Tensor({{1.0, 0.0, 0.0, 0.0}}), std::nullopt, std::nullopt, std::nullopt,
                          std::nullopt, 0.1);
    const LinearARX equivalent = sys.linear_arx();
    std::cout << "equivalent ARX model: order " << equivalent.order() << ", inputs "
              << equivalent.input_dim() << " ([u; w; v])\n";


    // Data ------------------------------------------------------------------------------------

    const Tensor x0 = Zonotope(Tensor::zeros({4}), Tensor::eye(4)).rand_point(M, rng);
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Tensor y = *sys.simulate(x0, double(K - 1) * 0.1, u).y();
    const Tensor noise = Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 1e-4)
                             .rand_point(M * K, rng)
                             .reshape(Shape{M, 1, K, 1});
    const Trajectory data(u, std::nullopt, y + noise, {}, 0.1);


    // Identification --------------------------------------------------------------------------

    const int64_t p = equivalent.order();
    const LinearARX dmd = LinearARX::identify(data, alg::Dmd{}, p);
    const LinearARX opt = LinearARX::identify(data, alg::SimulationFit{}, p);
    const auto error = [&](const LinearARX &fit) {
        const Tensor run = *fit.simulate(y.squeeze(1).slice(1, 0, p), double(K - 1) * 0.1, u).y();
        return (run - y).abs().max().item();
    };
    std::cout << "dmd: largest output error " << error(dmd) << "\n";
    std::cout << "opt: largest output error " << error(opt) << "\n";


    // Reachability ----------------------------------------------------------------------------

    // the first p outputs of a run known to 0.01, inputs in [-1, 1]
    const Tensor first = y.slice(0, 0, 1).reshape(Shape{K, 1}).slice(0, 0, p).reshape(Shape{p});
    const ReachProblem<> problem{.initial_set = Zonotope(first, Tensor::eye(p) * 0.01),
                                 .input_set = Zonotope(Tensor::zeros({1}), Tensor::eye(1)),
                                 .t_final = double(K - 1) * 0.1};
    const ReachSet<> R = opt.reach(problem);
    std::cout << "the last output set has " << R.time_point.back().nr_generators()
              << " generators, radius " << R.time_point.back().generators().abs().sum().item()
              << "\n";
    // the measured outputs of the first run lie in the sets
    int64_t inside = 0;
    for (int64_t k = 0; k < K; ++k) {
        inside += R.time_point[std::size_t(k)]
                          .contains(y.slice(0, 0, 1).reshape(Shape{K, 1}).slice(0, k, k + 1),
                                    "exact", 1e-6)
                          .all()
                      ? 1
                      : 0;
    }
    std::cout << "measured outputs in their sets: " << inside << " of " << K << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
