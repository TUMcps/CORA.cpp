// test_linear_sys_dt_identify - identify of linearSysDT: recovery, MATLAB CORA, the simulation fit
//
// From noise-free runs of a known system both algorithms recover [A c B]; on CORA's data the fit
// of "dmd" is MATLAB CORA's; on noisy runs (fixed seed) "opt" simulates with no larger error than
// "dmd"; the result does not depend on a second call; wrong calls are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/identify.m
// PROPERTY: contDynamics/@linearSysDT/identify.m
// CORA: contDynamics/@linearSysDT/private/priv_identifyDMD.m
// CORA: contDynamics/@linearSysDT/private/priv_identifyOpt.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_identifyDMD.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_identifyOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/matlab_reference_conform.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x+ = A x + B u + c of three states and two inputs.
LinearSysDT aux_truth() {
    return LinearSysDT(Tensor({{0.9, 0.1, 0.0}, {-0.1, 0.8, 0.2}, {0.0, -0.2, 0.95}}),
                       Tensor({{0.1, 0.0}, {0.0, 0.3}, {0.2, -0.1}}), test::vec({0.05, -0.02, 0.0}),
                       std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.2);
}

/// Runs of the system from random states under random inputs, as trajectories.
Trajectory aux_runs(const LinearSysDT &sys, Rng &rng, double noise) {
    const int64_t M = 6, K = 25;
    const Tensor x0 = Zonotope(Tensor::zeros({3}), Tensor::eye(3)).rand_point(M, rng);
    const Tensor u =
        Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M * K, rng).reshape(Shape{M, K, 2});
    const Trajectory T = sys.simulate(x0, double(K - 1) * sys.time_step(), u);
    const Tensor eps = Zonotope(Tensor::zeros({3}), Tensor::eye(3) * noise)
                           .rand_point(M * K, rng)
                           .reshape(Shape{M, 1, K, 3});
    return Trajectory(u.slice(1, 0, K - 1), *T.x() + eps, std::nullopt, {}, sys.time_step());
}

/// [A c B] of a system as one matrix.
Tensor aux_matrices(const LinearSysDT &sys) {
    return Tensor::concat({sys.A(), sys.c()->reshape(Shape{sys.dim(), 1}), *sys.B()}, 1);
}

/// Recovers the system.
void recovers_the_system(const std::string &b) {
    const LinearSysDT truth = aux_truth();
    Rng rng(2);
    const Trajectory T = aux_runs(truth, rng, 0.0);
    for (const alg::LinearIdentify &a :
         {alg::LinearIdentify(alg::Dmd{}), alg::LinearIdentify(alg::SimulationFit{})}) {
        const LinearSysDT sys = LinearSysDT::identify(T, a);
        check(test::close(aux_matrices(sys), aux_matrices(truth), 1e-8), b + ": [A c B]");
        check(test::close(sys.time_step(), 0.2), b + ": the sampling time");
    }
}

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    namespace ref = matlab_reference_conform;
    const Trajectory T(Tensor::from_data(ref::id_u, {3, 20, 1}),
                       Tensor::from_data(ref::id_x, {3, 1, 21, 2}), std::nullopt, {}, 0.1);
    const LinearSysDT sys = LinearSysDT::identify(T, alg::Dmd{});
    check(test::close(sys.A(), ref::dmd_A, 1e-9) && test::close(*sys.B(), ref::dmd_B, 1e-9) &&
              test::close(*sys.c(), ref::dmd_c, 1e-9),
          b + ": the fit of MATLAB CORA");
}

/// The fit is no worse.
void the_fit_is_no_worse(const std::string &b) {
    const LinearSysDT truth = aux_truth();
    Rng rng(9);
    const Trajectory T = aux_runs(truth, rng, 0.02);
    const auto error = [&](const LinearSysDT &sys) {
        const Trajectory S = sys.simulate(T.initial_state(), 24 * sys.time_step(),
                                          Tensor::concat({*T.u(), T.u()->slice(1, 23, 24)}, 1));
        return (*S.x() - *T.x()).square().sum().item();
    };
    const LinearSysDT dmd = LinearSysDT::identify(T, alg::Dmd{});
    const LinearSysDT fit = LinearSysDT::identify(T, alg::SimulationFit{});
    check(error(fit) <= error(dmd) * (1 + 1e-12), b + ": opt simulates at least as well");
    check(test::close(aux_matrices(LinearSysDT::identify(T, alg::SimulationFit{})),
                      aux_matrices(fit), 0),
          b + ": deterministic");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    const Trajectory no_states(Tensor({{1.0}}), std::nullopt, Tensor({{1.0}, {2.0}}), {}, 0.1);
    check(test::raises([&] { LinearSysDT::identify(no_states, alg::Dmd{}); }, Error::wrong_value),
          b + ": no states");
    Rng rng(1);
    const Trajectory T = aux_runs(aux_truth(), rng, 0.0);
    check(test::raises([&] { LinearSysDT::identify(T, alg::SimulationFit{.max_iterations = 0}); },
                       Error::wrong_value),
          b + ": no iteration");
    check(test::raises([&] { LinearSysDT::identify(T, alg::Dmd{}, -1.0); }, Error::wrong_value),
          b + ": a negative step");
    const Tensor on = LinearSysDT::identify(T, alg::Dmd{}).A();
    ChecksScope off(false);
    check(test::close(LinearSysDT::identify(T, alg::Dmd{}).A(), on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        recovers_the_system(b);
        matches_matlab_cora(b);
        the_fit_is_no_worse(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("linearSysDT identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
