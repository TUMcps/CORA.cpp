// test_nonlinear_sys_identify - identify of nonlinearSys: recovery, MATLAB CORA, the fits
//
// From fine runs of a system in the span of the templates, "dmd" and "sparse" recover it to the
// accuracy of the central differences and "opt" to that of the Runge-Kutta steps; on the van der
// Pol oscillator with the templates of its terms the fit of "dmd" is MATLAB CORA's; a second call
// gives the same model; wrong calls are refused, and the checks
// off do not change the fit.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/identify.m
// PROPERTY: contDynamics/@nonlinearSys/identify.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyDMD.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyOpt.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifySparse.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyNested.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_identifyNested.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_identifyDMD.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_identifyOpt.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_identifySparse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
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

/// x' = (x2, -x1 - 0.5 x2 + 0.2 x1^2 + u): in the span of "quad".
NonlinearSys aux_truth() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], -x[0] - 0.5 * x[1] + 0.2 * x[0] * x[0] + u[0]};
        },
        2, 1);
}

/// Runs of sys sampled every dt from random states under constant random inputs: 20 classical
/// Runge-Kutta steps per sample.
Trajectory aux_runs(const NonlinearSys &sys, Rng &rng, int64_t M, int64_t K, double dt) {
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 0.5).rand_point(M, rng);
    const int sub = 20;
    const double h = dt / sub;
    std::vector<Tensor> xs{x0};
    Tensor x = x0;
    for (int64_t k = 1; k < K; ++k) {
        for (int s = 0; s < sub; ++s) {
            const Tensor k1 = sys.dynamics(x, u), k2 = sys.dynamics(x + k1 * (h / 2), u);
            const Tensor k3 = sys.dynamics(x + k2 * (h / 2), u), k4 = sys.dynamics(x + k3 * h, u);
            x = x + (k1 + k2 * 2 + k3 * 2 + k4) * (h / 6);
        }
        xs.push_back(x);
    }
    const Tensor U = u.expand_dims(1).broadcast_to(Shape{M, K - 1, 1});
    return Trajectory(U, Tensor::stack(xs, 1).expand_dims(1), std::nullopt, {}, dt);
}

/// The largest difference of two vector fields at random points.
double aux_distance(const NonlinearSys &a, const NonlinearSys &b, Rng &rng) {
    const Tensor x = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(20, rng);
    const Tensor u = Zonotope(Tensor::zeros({1}), Tensor::eye(1) * 0.5).rand_point(20, rng);
    return (a.dynamics(x, u) - b.dynamics(x, u)).abs().max().item();
}

/// Recovers the system.
void recovers_the_system(const std::string &b) {
    const NonlinearSys truth = aux_truth();
    Rng rng(2);
    const Trajectory T = aux_runs(truth, rng, 6, 40, 0.02);
    const IdentifyBasis quad{.kind = "quad"};
    const NonlinearSys dmd = NonlinearSys::identify(T, alg::Dmd{}, quad);
    check(aux_distance(dmd, truth, rng) < 1e-2, b + ": dmd recovers the field");
    const NonlinearSys fit = NonlinearSys::identify(T, alg::SimulationFit{}, quad);
    check(aux_distance(fit, truth, rng) < 1e-5, b + ": opt recovers the field");
    const NonlinearSys sparse = NonlinearSys::identify(T, alg::Sparse{.threshold = 0.05}, quad);
    check(aux_distance(sparse, truth, rng) < 1e-2, b + ": sparse recovers the field");
    check(fit.dim() == 2 && fit.input_dim() == 1, b + ": the dimensions");
    const NonlinearSys again = NonlinearSys::identify(T, alg::SimulationFit{}, quad);
    check(aux_distance(again, fit, rng) == 0, b + ": deterministic");
}

/// Random fields whose components are nested templates, one of them of a sine, are recovered.
void recovers_nested_templates(const std::string &b) {
    Rng rng(3);
    for (int t = 0; t < 2; ++t) {
        const double a = rng.uniform(0.3, 1.0), c = rng.uniform(0.5, 1.5);
        const NonlinearSys truth(
            [a, c](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                return std::vector<Expr>{c * x[1] + u[0], sin(-a * x[0])};
            },
            2, 1);
        const Trajectory T = aux_runs(truth, rng, 6, 30, 0.02);
        const NonlinearSys fit = NonlinearSys::identify(T, alg::Nested{});
        check(fit.dim() == 2 && aux_distance(fit, truth, rng) < 1e-2,
              b + ": nested recovers the field");
    }
}

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    namespace ref = matlab_reference_identify;
    std::vector<double> t;
    for (int k = 0; k <= 80; ++k) {
        t.push_back(0.05 * k);
    }
    const Trajectory T(std::nullopt, Tensor::from_data(ref::B_x, {2, 1, 81, 2}), std::nullopt, t);
    const IdentifyBasis phi{.phi = [](const std::vector<Expr> &x, const std::vector<Expr> &) {
        return std::vector<Expr>{x[0], x[1], x[0] * x[0] * x[1], Expr(1.0)};
    }};
    const NonlinearSys sys = NonlinearSys::identify(T, alg::Dmd{}, phi);
    const Tensor points = Tensor::from_data(ref::A_points, {4, 2}) * 0.5;
    check(test::close(sys.dynamics(points), ref::B_dx, 1e-6), b + ": the fit of MATLAB CORA");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    Rng rng(1);
    const Trajectory T = aux_runs(aux_truth(), rng, 2, 10, 0.05);
    check(test::raises([&] { NonlinearSys::identify(T, alg::Dmd{}, {.kind = "quartic"}); },
                       Error::wrong_value),
          b + ": an unknown basis");
    check(test::raises([&] { NonlinearSys::identify(T, alg::Nested{.max_iterations = 0}); },
                       Error::wrong_value),
          b + ": no iteration");
    const NonlinearSys on = NonlinearSys::identify(T);
    ChecksScope off(false);
    check(aux_distance(NonlinearSys::identify(T), on, rng) == 0, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        recovers_the_system(b);
        recovers_nested_templates(b);
        matches_matlab_cora(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("nonlinearSys identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
