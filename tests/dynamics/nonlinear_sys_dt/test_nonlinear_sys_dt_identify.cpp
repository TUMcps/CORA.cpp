// test_nonlinear_sys_dt_identify - identify of nonlinearSysDT: recovery, MATLAB CORA, the fits
//
// From noise-free runs of a system in the span of the templates, "dmd", "opt" and "sparse" recover
// it (the identified map equals the true one at random points); "nested" fits a map that no
// polynomial template holds; on CORA's example the fit of "dmd" is MATLAB CORA's; on noisy runs
// (fixed seed) "opt" simulates with no larger error than "dmd"; a second call gives the same
// model; wrong calls are refused, and the checks off do not change the fit.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/identify.m
// PROPERTY: contDynamics/@nonlinearSysDT/identify.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifyDMD.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifyOpt.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifySparse.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_identifyNested.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_identifyDMD.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_identifyOpt.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_identifySparse.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_identifyNested.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys_dt/matlab_reference_identify.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x+ = (0.9 x1 + 0.1 x2^2 + 0.2 u, -0.2 x1 x2 + 0.8 x2), dt = 0.1: in the span of "quad".
NonlinearSysDT aux_truth() {
    return NonlinearSysDT(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.9 * x[0] + 0.1 * x[1] * x[1] + 0.2 * u[0],
                                     -0.2 * x[0] * x[1] + 0.8 * x[1]};
        },
        2, 1, 0.1);
}

/// Runs of sys from random states under random inputs (one per step), with noise of the given size.
Trajectory aux_runs(const NonlinearSysDT &sys, Rng &rng, double noise, int64_t M = 5,
                    int64_t K = 20) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Tensor x0 = Zonotope(Tensor::zeros({n}), Tensor::eye(n)).rand_point(M, rng);
    std::vector<Tensor> signal;
    std::optional<Tensor> u;
    if (m > 0) {
        u = Zonotope(Tensor::zeros({m}), Tensor::eye(m))
                .rand_point(M * (K - 1), rng)
                .reshape(Shape{M, K - 1, m});
        for (int64_t k = 0; k + 1 < K; ++k) {
            signal.push_back(u->slice(1, k, k + 1).squeeze(1));
        }
    }
    // the runs, and the noise on the measured states
    SimulationProblem problem{.initial_state = x0, .t_final = double(K - 1) * sys.time_step()};
    if (m > 0) {
        problem.input_signal = signal;
    }
    const Trajectory run = sys.simulate(problem);
    Tensor x = *run.x();
    if (noise > 0) {
        x = x + Zonotope(Tensor::zeros({n}), Tensor::eye(n) * noise)
                    .rand_point(M * K, rng)
                    .reshape(Shape{M, 1, K, n});
    }
    return Trajectory(u, x, std::nullopt, {}, sys.time_step());
}

/// The largest difference of two maps at random points.
double aux_distance(const NonlinearSysDT &a, const NonlinearSysDT &b, Rng &rng) {
    const Tensor x = Zonotope(Tensor::zeros({a.dim()}), Tensor::eye(a.dim())).rand_point(20, rng);
    std::optional<Tensor> u;
    if (a.input_dim() > 0) {
        u = Zonotope(Tensor::zeros({a.input_dim()}), Tensor::eye(a.input_dim()))
                .rand_point(20, rng);
    }
    return (a.next_state(x, u) - b.next_state(x, u)).abs().max().item();
}

/// Recovers the system.
void recovers_the_system(const std::string &b) {
    const NonlinearSysDT truth = aux_truth();
    Rng rng(2);
    const Trajectory T = aux_runs(truth, rng, 0.0);
    for (const alg::NonlinearIdentify &a :
         {alg::NonlinearIdentify(alg::Dmd{}), alg::NonlinearIdentify(alg::SimulationFit{}),
          alg::NonlinearIdentify(alg::Sparse{.threshold = 1e-3})}) {
        const NonlinearSysDT sys = NonlinearSysDT::identify(T, a, {.kind = "quad"});
        check(aux_distance(sys, truth, rng) < 1e-7,
              b + ": " + alg::name_of(a) + " recovers the map");
        check(test::close(sys.time_step(), 0.1), b + ": the sampling time");
    }
}

/// Nested templates fit a map outside the polynomials.
void nested_templates_fit(const std::string &b) {
    // x+ = cos(2 x) (CORA's motivation of "nested")
    const NonlinearSysDT truth(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{cos(2.0 * x[0])}; }, 1, 1.0);
    Rng rng(4);
    const Trajectory T = aux_runs(truth, rng, 0.0, 6, 8);
    const NonlinearSysDT sys = NonlinearSysDT::identify(T, alg::Nested{});
    check(aux_distance(sys, truth, rng) < 1e-6, b + ": nested fits cos(2 x)");
}

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    namespace ref = matlab_reference_identify;
    const Trajectory T(std::nullopt, Tensor::from_data(ref::A_x, {3, 1, 21, 2}), std::nullopt, {},
                       1.0);
    const NonlinearSysDT sys = NonlinearSysDT::identify(T, alg::Dmd{});
    const Tensor next = sys.next_state(Tensor::from_data(ref::A_points, {4, 2}));
    check(test::close(next, ref::A_next, 1e-6), b + ": the fit of MATLAB CORA");
}

/// The fit is no worse.
void the_fit_is_no_worse(const std::string &b) {
    const NonlinearSysDT truth = aux_truth();
    Rng rng(9);
    const Trajectory T = aux_runs(truth, rng, 0.01);
    const auto error = [&](const NonlinearSysDT &sys) {
        std::vector<Tensor> signal;
        signal.reserve(19);
        for (int64_t k = 0; k < 19; ++k) {
            signal.push_back(T.u()->slice(1, k, k + 1).squeeze(1));
        }
        const Trajectory run = sys.simulate({.initial_state = T.initial_state(),
                                             .t_final = 19 * sys.time_step(),
                                             .input_signal = signal});
        return (*run.x() - *T.x()).square().sum().item();
    };
    const IdentifyBasis quad{.kind = "quad"};
    const NonlinearSysDT dmd = NonlinearSysDT::identify(T, alg::Dmd{}, quad);
    const NonlinearSysDT fit = NonlinearSysDT::identify(T, alg::SimulationFit{}, quad);
    check(error(fit) <= error(dmd) * (1 + 1e-12), b + ": opt simulates at least as well");
    const NonlinearSysDT again = NonlinearSysDT::identify(T, alg::SimulationFit{}, quad);
    check(aux_distance(again, fit, rng) == 0, b + ": deterministic");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    const Trajectory no_states(Tensor({{1.0}}), std::nullopt, Tensor({{1.0}, {2.0}}), {}, 0.1);
    check(test::raises([&] { NonlinearSysDT::identify(no_states); }, Error::wrong_value),
          b + ": no states");
    Rng rng(1);
    const Trajectory T = aux_runs(aux_truth(), rng, 0.0);
    check(test::raises([&] { NonlinearSysDT::identify(T, alg::Dmd{}, {.kind = "quartic"}); },
                       Error::wrong_value),
          b + ": an unknown basis");
    check(test::raises([&] { NonlinearSysDT::identify(T, alg::Sparse{.threshold = -1}); },
                       Error::wrong_value),
          b + ": a negative threshold");
    check(test::raises([&] { NonlinearSysDT::identify(T, alg::Dmd{}, {}, -0.1); },
                       Error::wrong_value),
          b + ": a negative step");
    const NonlinearSysDT on = NonlinearSysDT::identify(T);
    ChecksScope off(false);
    check(aux_distance(NonlinearSysDT::identify(T), on, rng) == 0, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        recovers_the_system(b);
        nested_templates_fit(b);
        matches_matlab_cora(b);
        the_fit_is_no_worse(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("nonlinearSysDT identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
