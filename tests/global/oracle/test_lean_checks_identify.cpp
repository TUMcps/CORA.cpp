// test_lean_checks_identify - identified models against the least sum of squares
//
// identify and estimate_parameter fit a model that is linear in its coefficients to noisy data.
// The oracle solves the normal equations of the same regressors and targets exactly and accepts the
// predictions of CORA.cpp's model if their sum of squares is within 1e-8 of the least; it says no
// on predictions that are moved.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/identify.m [checked]
// ORACLE: contDynamics/@linearSysDT/identify.m [checked]
// ORACLE: contDynamics/@linearARX/identify.m [checked]
// ORACLE: contDynamics/@nonlinearSys/identify.m [checked]
// ORACLE: contDynamics/@nonlinearSysDT/identify.m [checked]
// ORACLE: contDynamics/@nonlinearARX/identify.m [checked]
// ORACLE: contDynamics/@nonlinParamSys/estimateParameter.m [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using tensor::Expr;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// Uniform numbers in [-scale, scale] of the shape.
Tensor aux_random(Rng &rng, const Shape &shape, double scale = 1) {
    int64_t size = 1;
    for (const int64_t d : shape) {
        size *= d;
    }
    return Tensor::from_data(rng.uniform(std::size_t(size), -scale, scale), shape);
}

/// The verdict yes on the predictions P of the targets Y on the regressors X (N rows each), and no
/// on moved ones.
void aux_check(const std::string &what, const Tensor &X, const Tensor &Y, const Tensor &P) {
    const auto with = [&](const Tensor &predictions) {
        return Json::object()
            .set("n", Json(X.size(1)))
            .set("nOut", Json(Y.size(1)))
            .set("X", rows(X))
            .set("Y", rows(Y))
            .set("P", rows(predictions))
            .set("tol", num(kTol));
    };
    yes(what, "global.checkLeastSquares", with(P));
    no(what + ", moved predictions", "global.checkLeastSquares", with(P + 0.1));
}

/// Three noisy runs of K points of x+ = A x + c + B u (2 states, 1 input).
Trajectory aux_linear_data(Rng &rng, int64_t M = 3, int64_t K = 12) {
    const Tensor A({{0.9, 0.2}, {-0.1, 0.8}}), B({{0.1}, {0.5}}), c({0.05, -0.02});
    const Tensor u = aux_random(rng, {M, K, 1});
    Tensor x = aux_random(rng, {M, 2});
    std::vector<Tensor> states{x};
    for (int64_t k = 0; k + 1 < K; ++k) {
        x = x.matmul(A.matrix_transpose()) + c +
            u.slice(1, k, k + 1).squeeze(1).matmul(B.matrix_transpose()) +
            aux_random(rng, {M, 2}, 0.001);
        states.push_back(x);
    }
    return Trajectory(u, Tensor::stack(states, 1).expand_dims(1), std::nullopt, {}, 0.5);
}

/// The regressors [x, 1, u] of the linear systems.
Tensor aux_linear_regressors(const DataPoints &points) {
    return Tensor::concat({points.x, points.x.slice(1, 0, 1) * 0.0 + 1.0, points.u}, 1);
}

/// x A^T + c + u B^T.
Tensor aux_linear_prediction(const DataPoints &points, const Tensor &A,
                             const std::optional<Tensor> &B, const std::optional<Tensor> &c) {
    Tensor P = points.x.matmul(A.matrix_transpose()) + points.u.matmul(B->matrix_transpose());
    return c ? P + *c : P;
}


/// Three noisy runs of x' = A x + c + B u sampled every 0.05 by Euler steps.
Trajectory aux_flow_data(Rng &rng, int64_t M = 3, int64_t K = 30) {
    const Tensor A({{-1.0, 2.0}, {-2.0, -1.0}}), B({{1.0}, {3.0}}), c({0.5, -0.2});
    const Tensor u = aux_random(rng, {M, K, 1});
    Tensor x = aux_random(rng, {M, 2});
    std::vector<Tensor> states{x};
    for (int64_t k = 0; k + 1 < K; ++k) {
        const Tensor dx = x.matmul(A.matrix_transpose()) + c +
                          u.slice(1, k, k + 1).squeeze(1).matmul(B.matrix_transpose());
        x = x + dx * 0.05 + aux_random(rng, {M, 2}, 0.0001);
        states.push_back(x);
    }
    return Trajectory(u, Tensor::stack(states, 1).expand_dims(1), std::nullopt, {}, 0.05);
}


// The systems -------------------------------------------------------------------------------------

void aux_linear(Rng &rng) {
    const Trajectory T = aux_linear_data(rng);
    // discrete time: the next states
    const DataPoints discrete = T.data_points(false);
    const LinearSysDT dt = LinearSysDT::identify(T, "dmd");
    aux_check("linearSysDT", aux_linear_regressors(discrete), discrete.x_next,
              aux_linear_prediction(discrete, dt.A(), dt.B(), dt.c()));
    // continuous time: the derivatives by central differences
    const Trajectory F = aux_flow_data(rng);
    const DataPoints derivative = F.data_points(true);
    const LinearSys ct = LinearSys::identify(F, "dmd");
    aux_check("linearSys", aux_linear_regressors(derivative), derivative.dx,
              aux_linear_prediction(derivative, ct.A(), ct.B(), ct.c()));
}

void aux_arx(Rng &rng) {
    // y(k) = 0.5 y(k-1) - 0.2 y(k-2) + 0.3 u(k) + 0.1 u(k-1) with noise
    const int64_t M = 2, K = 20;
    const std::vector<double> u = rng.uniform(std::size_t(M * K), -1.0, 1.0),
                              w = rng.uniform(std::size_t(M * K), -0.01, 0.01);
    std::vector<double> y(std::size_t(M * K), 0.0);
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            const auto i = std::size_t(r * K + k);
            y[i] = k < 2 ? w[i] * 50
                         : 0.5 * y[i - 1] - 0.2 * y[i - 2] + 0.3 * u[i] + 0.1 * u[i - 1] + w[i];
        }
    }
    const Trajectory T(Tensor::from_data(u, {M, K, 1}), std::nullopt,
                       Tensor::from_data(y, {M, 1, K, 1}), {}, 0.1);
    const LinearARX sys = LinearARX::identify(T, "dmd", 2);
    const std::vector<double> a = sys.A_bar().data(), b = sys.B_bar().data();
    // the regressors [y(k-1), y(k-2), u(k), u(k-1), u(k-2)]
    std::vector<double> X, Y, P;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t k = 2; k < K; ++k) {
            const auto i = std::size_t(r * K + k);
            X.insert(X.end(), {y[i - 1], y[i - 2], u[i], u[i - 1], u[i - 2]});
            Y.push_back(y[i]);
            P.push_back(a[0] * y[i - 1] + a[1] * y[i - 2] + b[0] * u[i] + b[1] * u[i - 1] +
                        b[2] * u[i - 2]);
        }
    }
    const int64_t N = M * (K - 2);
    aux_check("linearARX", Tensor::from_data(X, {N, 5}), Tensor::from_data(Y, {N, 1}),
              Tensor::from_data(P, {N, 1}));
}

/// The templates [x1, x2, x1 x2, u, 1] of the nonlinear systems.
Vars aux_phi(const Vars &x, const Vars &u) { return {x[0], x[1], x[0] * x[1], u[0], Expr(1.0)}; }

/// The values of the templates at the rows of x and u.
Tensor aux_features(const Tensor &x, const Tensor &u) {
    const Tensor x1 = x.slice(1, 0, 1), x2 = x.slice(1, 1, 2);
    return Tensor::concat({x1, x2, x1.multiply(x2), u, x1 * 0.0 + 1.0}, 1);
}

void aux_nonlinear(Rng &rng) {
    const Trajectory T = aux_linear_data(rng);
    const IdentifyBasis basis{.phi = InputVectorField(aux_phi)};
    const DataPoints discrete = T.data_points(false);
    const NonlinearSysDT dt = NonlinearSysDT::identify(T, "dmd", basis);
    aux_check("nonlinearSysDT", aux_features(discrete.x, discrete.u), discrete.x_next,
              dt.simulate({.initial_state = discrete.x, .input = discrete.u, .t_final = 0.5})
                  .points()
                  .back());
    const Trajectory F = aux_flow_data(rng);
    const DataPoints derivative = F.data_points(true);
    const NonlinearSys ct = NonlinearSys::identify(F, "dmd", basis);
    aux_check("nonlinearSys", aux_features(derivative.x, derivative.u), derivative.dx,
              ct.dynamics(derivative.x, derivative.u));
}

void aux_nonlinear_arx(Rng &rng) {
    // y(k) = 0.5 y(k-1) + 0.1 y(k-1)^2 + 0.3 u(k) with noise
    const int64_t M = 2, K = 20;
    const std::vector<double> u = rng.uniform(std::size_t(M * K), -1.0, 1.0),
                              w = rng.uniform(std::size_t(M * K), -0.01, 0.01);
    std::vector<double> y(std::size_t(M * K), 0.0);
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            const auto i = std::size_t(r * K + k);
            y[i] =
                k < 1 ? w[i] * 50 : 0.5 * y[i - 1] + 0.1 * y[i - 1] * y[i - 1] + 0.3 * u[i] + w[i];
        }
    }
    const Trajectory T(Tensor::from_data(u, {M, K, 1}), std::nullopt,
                       Tensor::from_data(y, {M, 1, K, 1}), {}, 0.1);
    // the templates of the window [y(k-1)] and the inputs [u(k-1), u(k)]
    const IdentifyBasis basis{.phi = InputVectorField([](const Vars &v, const Vars &in) {
                                  return Vars{v[0], v[0] * v[0], in[0], in[1], Expr(1.0)};
                              })};
    const NonlinearARX sys = NonlinearARX::identify(T, "dmd", 1, basis);
    std::vector<double> X, Y, window, inputs;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t k = 1; k < K; ++k) {
            const auto i = std::size_t(r * K + k);
            X.insert(X.end(), {y[i - 1], y[i - 1] * y[i - 1], u[i - 1], u[i], 1.0});
            Y.push_back(y[i]);
            window.push_back(y[i - 1]);
            inputs.insert(inputs.end(), {u[i - 1], u[i]});
        }
    }
    const int64_t N = M * (K - 1);
    aux_check(
        "nonlinearARX", Tensor::from_data(X, {N, 5}), Tensor::from_data(Y, {N, 1}),
        sys.next_output(Tensor::from_data(window, {N, 1}), Tensor::from_data(inputs, {N, 2})));
}

void aux_parameters(Rng &rng) {
    // x' = (p1 x2 + u, p2 x1 + p1 x1 x2), linear in the parameters
    const NonlinParamSys sys(
        [](const Vars &x, const Vars &u, const Vars &p) {
            return Vars{p[0] * x[1] + u[0], p[1] * x[0] + p[0] * x[0] * x[1]};
        },
        2, 1, 2);
    const Trajectory T = aux_linear_data(rng);
    const std::vector<double> p = sys.estimate_parameter(T).data();
    // the rows of both states below each other: the derivatives without the part free of p
    const DataPoints points = T.data_points(true);
    const Tensor x1 = points.x.slice(1, 0, 1), x2 = points.x.slice(1, 1, 2);
    const Tensor first = Tensor::concat({x2, x2 * 0.0}, 1),
                 second = Tensor::concat({x1.multiply(x2), x1}, 1);
    const Tensor X = Tensor::concat({first, second}, 0);
    const Tensor Y =
        Tensor::concat({points.dx.slice(1, 0, 1) - points.u, points.dx.slice(1, 1, 2)}, 0);
    aux_check("estimateParameter", X, Y, X.matmul(Tensor({{p[0]}, {p[1]}})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkLeastSquares")) {
        return test::finish("lean checks of identified models");
    }
    oracle::run("global.checkLeastSquares", [](oracle::Random &) {
        Rng rng(3);
        aux_linear(rng);
        aux_arx(rng);
        aux_nonlinear(rng);
        aux_nonlinear_arx(rng);
        aux_parameters(rng);
    });
    return test::finish("lean checks of identified models");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
