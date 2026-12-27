// test_linear_arx_identify - linearARX identify: recovery, MATLAB CORA, the simulation fit
//
// From noise-free runs of CORA's example both algorithms recover its matrices; on the runs of
// MATLAB CORA the fit of "dmd" is MATLAB CORA's; on noisy runs (fixed seed) "opt" simulates with no
// larger error than "dmd" and a second call gives the same model; wrong calls are refused,
// and the checks off do not change the fit.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@linearARX/identify.m
// PROPERTY: contDynamics/@linearARX/identify.m
// CORA: contDynamics/@linearARX/private/priv_identifyDMD.m
// CORA: contDynamics/@linearARX/private/priv_identifyOpt.m
// PROPERTY: contDynamics/@linearARX/private/priv_identifyDMD.m
// PROPERTY: contDynamics/@linearARX/private/priv_identifyOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_arx/arx_testing.h"
#include "dynamics/linear_arx/matlab_reference_arx.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Runs of the model under random inputs, with noise on the outputs.
Trajectory aux_runs(const LinearARX &sys, Rng &rng, double noise, int64_t M = 4, int64_t K = 30) {
    const Tensor y0 =
        Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M * 2, rng).reshape(Shape{M, 2, 2});
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    Tensor y = *sys.simulate(y0, double(K - 1) * sys.time_step(), u).y();
    if (noise > 0) {
        y = y + Zonotope(Tensor::zeros({2}), Tensor::eye(2) * noise)
                    .rand_point(M * K, rng)
                    .reshape(Shape{M, 1, K, 2});
    }
    return Trajectory(u, std::nullopt, y, {}, sys.time_step());
}

/// Recovers the model.
void recovers_the_model(const std::string &b) {
    const LinearARX truth = test::arx::linear();
    Rng rng(2);
    const Trajectory T = aux_runs(truth, rng, 0.0);
    for (const alg::LinearIdentify &a :
         {alg::LinearIdentify(alg::Dmd{}), alg::LinearIdentify(alg::SimulationFit{})}) {
        const LinearARX sys = LinearARX::identify(T, a, 2);
        check(test::close(sys.A_bar(), truth.A_bar(), 1e-9) &&
                  test::close(sys.B_bar(), truth.B_bar(), 1e-9),
              b + ": " + alg::name_of(a) + " recovers A_bar and B_bar");
    }
}

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    namespace ref = matlab_reference_arx;
    const Trajectory T(Tensor::from_data(ref::D_u, {3, 30, 1}), std::nullopt,
                       Tensor::from_data(ref::D_y, {3, 1, 30, 2}), {}, 0.1);
    const LinearARX sys = LinearARX::identify(T, alg::Dmd{}, 2);
    std::vector<double> A = ref::D_A1, B = ref::D_B0;
    A.insert(A.end(), ref::D_A2.begin(), ref::D_A2.end());
    B.insert(B.end(), ref::D_B1.begin(), ref::D_B1.end());
    B.insert(B.end(), ref::D_B2.begin(), ref::D_B2.end());
    check(test::close(sys.A_bar(), A, 1e-9) && test::close(sys.B_bar(), B, 1e-9),
          b + ": the fit of MATLAB CORA");
}

/// The fit is no worse.
void the_fit_is_no_worse(const std::string &b) {
    Rng rng(9);
    const Trajectory T = aux_runs(test::arx::linear(), rng, 0.05);
    const auto error = [&](const LinearARX &sys) {
        const Tensor y = *T.y();
        const Tensor sim = *sys.simulate(y.squeeze(1).slice(1, 0, 2), 2.9, T.u()).y();
        return (sim - y).square().sum().item();
    };
    const LinearARX dmd = LinearARX::identify(T, alg::Dmd{}, 2);
    const LinearARX fit = LinearARX::identify(T, alg::SimulationFit{}, 2);
    check(error(fit) <= error(dmd) * (1 + 1e-12), b + ": opt simulates at least as well");
    check(test::close(LinearARX::identify(T, alg::SimulationFit{}, 2).A_bar(), fit.A_bar(), 0),
          b + ": deterministic");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    Rng rng(1);
    const Trajectory T = aux_runs(test::arx::linear(), rng, 0.0, 2, 10);
    check(test::raises([&] { LinearARX::identify(T, alg::Dmd{}, 0); }, Error::wrong_value),
          b + ": order 0");
    check(test::raises([&] { LinearARX::identify(T, alg::Dmd{}, 12); }, Error::wrong_value),
          b + ": too short");
    const Trajectory no_inputs(std::nullopt, std::nullopt, T.y(), {}, 0.1);
    check(test::raises([&] { LinearARX::identify(no_inputs, alg::Dmd{}); }, Error::wrong_value),
          b + ": no inputs");
    const Tensor on = LinearARX::identify(T, alg::Dmd{}).A_bar();
    ChecksScope off(false);
    check(test::close(LinearARX::identify(T, alg::Dmd{}).A_bar(), on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        recovers_the_model(b);
        matches_matlab_cora(b);
        the_fit_is_no_worse(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("linearARX identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
