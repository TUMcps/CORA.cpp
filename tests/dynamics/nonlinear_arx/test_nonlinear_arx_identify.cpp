// test_nonlinear_arx_identify - nonlinearARX identify: recovery and the simulation fit
//
// CORA identifies by genetic programming, which is not ported (docs/cora-differences.md); here the
// templates of a basis. From noise-free runs of a model in the span of the templates, "dmd",
// "opt" and "sparse" recover its equation (equal at random windows and inputs), and an algorithm
// by its name is the algorithm of that type with the same options; on noisy runs
// (fixed seed) "opt" simulates with no larger error than "dmd" and a second call gives the same
// model; wrong calls are refused, and the checks off do not change the fit.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/identify.m
// PROPERTY: contDynamics/@nonlinearARX/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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

/// y(k) = 0.5 y(k-1) - 0.2 y(k-2) + 0.1 y(k-1)^2 + 0.3 u(k) + 0.1 u(k-1) y(k-1), p = 2: in the
/// span of "quad" with inputs that may multiply.
NonlinearARX aux_truth() {
    return NonlinearARX(
        [](const std::vector<Expr> &y, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.5 * y[1] - 0.2 * y[0] + 0.1 * y[1] * y[1] + 0.3 * u[2] +
                                     0.1 * u[1] * y[1]};
        },
        1, 1, 2, 0.1);
}

/// Runs of the model under random inputs, with noise on the outputs.
Trajectory aux_runs(const NonlinearARX &sys, Rng &rng, double noise, int64_t M = 5,
                    int64_t K = 25) {
    const Tensor y0 =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * 2, rng).reshape(Shape{M, 2, 1});
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    Tensor y = *sys.simulate(y0, double(K - 1) * sys.time_step(), u).y();
    if (noise > 0) {
        y = y + Zonotope(Tensor::zeros({1}), Tensor::eye(1) * noise)
                    .rand_point(M * K, rng)
                    .reshape(Shape{M, 1, K, 1});
    }
    return Trajectory(u, std::nullopt, y, {}, sys.time_step());
}

/// The largest difference of two equations at random windows and inputs.
double aux_distance(const NonlinearARX &a, const NonlinearARX &b, Rng &rng) {
    const Tensor w = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(20, rng);
    const Tensor u = Zonotope(Tensor::zeros({3}), Tensor::eye(3)).rand_point(20, rng);
    return (a.next_output(w, u) - b.next_output(w, u)).abs().max().item();
}

/// Recovers the model.
void recovers_the_model(const std::string &b) {
    const NonlinearARX truth = aux_truth();
    Rng rng(2);
    const Trajectory T = aux_runs(truth, rng, 0.0);
    const IdentifyBasis quad{.kind = "quad", .input_affine = false};
    for (const alg::NonlinearIdentify &a :
         {alg::NonlinearIdentify(alg::Dmd{}), alg::NonlinearIdentify(alg::SimulationFit{}),
          alg::NonlinearIdentify(alg::Sparse{.threshold = 1e-3})}) {
        const NonlinearARX sys = NonlinearARX::identify(T, a, 2, quad);
        check(aux_distance(sys, truth, rng) < 1e-7, b + ": " + alg::name_of(a) + " recovers f");
        check(sys.order() == 2 && sys.output_dim() == 1 && sys.input_dim() == 1,
              b + ": the dimensions");
    }
}

/// An algorithm by its name is the algorithm of that name with the options given.
void by_name_is_by_type(const std::string &b) {
    Rng rng(3);
    const Trajectory T = aux_runs(aux_truth(), rng, 0.0, 2, 12);
    const IdentifyBasis quad{.kind = "quad", .input_affine = false};
    check(aux_distance(NonlinearARX::identify(T, "dmd", 2, quad),
                       NonlinearARX::identify(T, alg::Dmd{}, 2, quad), rng) == 0,
          b + ": dmd by its name");
    check(aux_distance(NonlinearARX::identify(T, "opt", 2, quad),
                       NonlinearARX::identify(T, alg::SimulationFit{}, 2, quad), rng) == 0,
          b + ": opt by its name");
    check(aux_distance(
              NonlinearARX::identify(T, "sparse", 2, quad, std::nullopt, {{"threshold", 1e-3}}),
              NonlinearARX::identify(T, alg::Sparse{.threshold = 1e-3}, 2, quad), rng) == 0,
          b + ": sparse by its name, with its option");
    check(aux_distance(
              NonlinearARX::identify(T, "nested", 2, quad, std::nullopt, {{"max_iterations", 5}}),
              NonlinearARX::identify(T, alg::Nested{.max_iterations = 5}, 2, quad), rng) == 0,
          b + ": nested by its name, with its option");
    check(test::raises([&] { NonlinearARX::identify(T, "nope", 2, quad); }, Error::wrong_value),
          b + ": an unknown name");
}

/// The fit is no worse.
void the_fit_is_no_worse(const std::string &b) {
    Rng rng(9);
    const Trajectory T = aux_runs(aux_truth(), rng, 0.02);
    const IdentifyBasis quad{.kind = "quad", .input_affine = false};
    const auto error = [&](const NonlinearARX &sys) {
        const Tensor y = *T.y();
        const Tensor sim = *sys.simulate(y.squeeze(1).slice(1, 0, 2), 2.4, T.u()).y();
        return (sim - y).square().sum().item();
    };
    const NonlinearARX dmd = NonlinearARX::identify(T, alg::Dmd{}, 2, quad);
    const NonlinearARX fit = NonlinearARX::identify(T, alg::SimulationFit{}, 2, quad);
    check(error(fit) <= error(dmd) * (1 + 1e-12), b + ": opt simulates at least as well");
    check(aux_distance(NonlinearARX::identify(T, alg::SimulationFit{}, 2, quad), fit, rng) == 0,
          b + ": deterministic");
}

/// Wrong calls are refused.
void wrong_calls_are_refused(const std::string &b) {
    Rng rng(1);
    const Trajectory T = aux_runs(aux_truth(), rng, 0.0, 2, 8);
    check(test::raises([&] { NonlinearARX::identify(T, alg::Dmd{}, 0); }, Error::wrong_value),
          b + ": order 0");
    check(test::raises([&] { NonlinearARX::identify(T, alg::Dmd{}, 9); }, Error::wrong_value),
          b + ": too short");
    check(test::raises([&] { NonlinearARX::identify(T, alg::Dmd{}, 2, {.kind = "x"}); },
                       Error::wrong_value),
          b + ": an unknown basis");
    const NonlinearARX on = NonlinearARX::identify(T);
    ChecksScope off(false);
    check(aux_distance(NonlinearARX::identify(T), on, rng) == 0, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        recovers_the_model(b);
        by_name_is_by_type(b);
        the_fit_is_no_worse(b);
        wrong_calls_are_refused(b);
    });
    return test::finish("nonlinearARX identify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
