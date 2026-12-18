// test_linear_sys_identify - linearSys identify: MATLAB CORA and recovery
//
// "dmd" on CORA's run of a rotation gives CORA's fit; "opt" recovers [A c B] from noise-free runs,
// since its simulation is exact; wrong calls are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/identify.m
// CORA: contDynamics/@linearSys/private/priv_identifyDMD.m
// CORA: contDynamics/@linearSys/private/priv_identifyOpt.m
// PROPERTY: contDynamics/@linearSys/identify.m
// PROPERTY: contDynamics/@linearSys/private/priv_identifyDMD.m
// PROPERTY: contDynamics/@linearSys/private/priv_identifyOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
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

namespace ref = matlab_reference_conform;

/// Dmd matches matlab.
void dmd_matches_matlab(const std::string &b) {
    const int64_t K = int64_t(ref::cont_t.size());
    const Trajectory T(std::nullopt, Tensor::from_data(ref::cont_x, {K, 2}), std::nullopt,
                       ref::cont_t);
    const LinearFit fit = LinearSys::identify(T, alg::Dmd{});
    check(test::close(fit.sys.A(), ref::cont_A, 1e-8) && test::close(fit.c, ref::cont_c, 1e-6),
          b + ": the fit of MATLAB CORA");
}

/// Dmd recovers A of a known system from its own trajectories (the derivatives are central
/// differences of step 0.01, so the match is to 1e-2).
void dmd_recovers_the_system(const std::string &b) {
    const LinearSys truth(Tensor({{-0.5, 1.0}, {-1.0, -0.3}}), Tensor({{0.0}, {1.0}}));
    const LinearSysDT sampled = truth.linear_sys_dt(0.01);
    Rng rng(4);
    const int64_t M = 5, K = 60;
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u = Tensor::zeros({M, K, 1});
    const Trajectory run = sampled.simulate(x0, double(K - 1) * 0.01, u);
    const Trajectory T(u, run.x(), std::nullopt, run.t());
    const LinearFit fit = LinearSys::identify(T, alg::Dmd{});
    check(test::close(fit.sys.A(), truth.A(), 1e-2) && test::close(fit.c, {0.0, 0.0}, 1e-2),
          b + ": dmd recovers A and c");
}

/// Opt recovers the system.
void opt_recovers_the_system(const std::string &b) {
    const LinearSys truth(Tensor({{-0.5, 1.0}, {-1.0, -0.3}}), Tensor({{0.0}, {1.0}}));
    const LinearSysDT sampled = truth.linear_sys_dt(0.1);
    Rng rng(6);
    const int64_t M = 4, K = 30;
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Trajectory run = sampled.simulate(x0, double(K - 1) * 0.1, u);
    // the states at their times, as measured
    const Trajectory T(u, run.x(), std::nullopt, run.t());
    const LinearFit fit = LinearSys::identify(T, alg::SimulationFit{});
    check(test::close(fit.sys.A(), truth.A(), 1e-6) &&
              test::close(*fit.sys.B(), *truth.B(), 1e-6) && test::close(fit.c, {0.0, 0.0}, 1e-6),
          b + ": opt recovers [A c B]");
    const Trajectory no_times(std::nullopt, Tensor({{0.0}, {1.0}}), std::nullopt);
    check(test::raises([&] { LinearSys::identify(no_times, alg::Dmd{}); }, Error::wrong_value),
          b + ": no times");
    const Tensor on = LinearSys::identify(T, alg::Dmd{}).c;
    ChecksScope off(false);
    check(test::close(LinearSys::identify(T, alg::Dmd{}).c, on, 0), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        dmd_matches_matlab(b);
        dmd_recovers_the_system(b);
        opt_recovers_the_system(b);
    });
    return test::finish("linearSys identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
