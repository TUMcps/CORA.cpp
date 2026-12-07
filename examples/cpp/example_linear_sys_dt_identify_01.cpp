// example_linear_sys_dt_identify_01 - identification of a linear system, discrete and continuous
//
// Runs of a damped oscillator with an input are recorded; identify fits a discrete-time system
// [A c B] by dynamic mode decomposition ("dmd") and by the simulation fit ("opt"), and a
// continuous-time one from the same data. The fits are compared with the truth.
//
// Syntax:
//           build/examples/cpp/example_linear_sys_dt_identify_01
//
// Outputs:
//           the identified matrices and their errors
//
// See also: example_linear_sys_dt_conform_01_pedestrian

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>


using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    // System Dynamics -------------------------------------------------------------------------

    // the truth, unknown to the identification: x' = A x + B u, sampled every 0.1
    const LinearSys truth(Tensor({{-0.2, 1.0}, {-1.0, -0.2}}), Tensor({{0.0}, {1.0}}));
    const LinearSysDT sampled = truth.linear_sys_dt(0.1);


    // Data ------------------------------------------------------------------------------------

    Rng rng(0);
    const int64_t M = 5, K = 40;
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Trajectory run = sampled.simulate(x0, (K - 1) * 0.1, u);
    // noise of 1e-3 on the measured states
    const Tensor noise = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 1e-3)
                             .rand_point(M * K, rng)
                             .reshape(Shape{M, 1, K, 2});
    const Trajectory data(u, *run.x() + noise, std::nullopt, run.t());


    // Identification --------------------------------------------------------------------------

    const LinearSysDT dmd = LinearSysDT::identify(data, alg::Dmd{});
    const LinearSysDT opt = LinearSysDT::identify(data, alg::SimulationFit{});
    const LinearFit cont = LinearSys::identify(data, alg::SimulationFit{});


    // Evaluation ------------------------------------------------------------------------------

    const auto error = [](const Tensor &a, const Tensor &b) { return (a - b).abs().max().item(); };
    std::cout << "discrete A, dmd: largest error " << error(dmd.A(), sampled.A()) << "\n";
    std::cout << "discrete A, opt: largest error " << error(opt.A(), sampled.A()) << "\n";
    std::cout << "continuous A, opt: largest error " << error(cont.sys.A(), truth.A()) << "\n";
    const std::vector<double> A = cont.sys.A().data();
    std::cout << "identified continuous A: [" << A[0] << ", " << A[1] << "; " << A[2] << ", "
              << A[3] << "]\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
