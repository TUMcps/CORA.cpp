// test_dynamics_constructors_property - the constructors of the systems on random data
//
// A system evaluates the f of its definition: A x + B u + c for a linear system (dense and sparse),
// the matrix C + sum_i p_i G_i at the parameters p for a parametric one, f, g and h as given for a
// differential-algebraic one, and the plant with the held network outputs as states of zero
// derivative for a network-controlled one. Names and dimensions are those of the data, the flow is
// that of f, and wrong sizes are refused.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@contDynamics/contDynamics.m
// CORA: contDynamics/@linearSys/linearSys.m
// CORA: contDynamics/@linParamSys/linParamSys.m
// CORA: contDynamics/@nonlinDASys/nonlinDASys.m
// CORA: contDynamics/@neurNetContrSys/neurNetContrSys.m
// PROPERTY: contDynamics/@contDynamics/contDynamics.m
// PROPERTY: contDynamics/@linearSys/linearSys.m
// PROPERTY: contDynamics/@linParamSys/linParamSys.m
// PROPERTY: contDynamics/@nonlinDASys/nonlinDASys.m
// PROPERTY: contDynamics/@neurNetContrSys/neurNetContrSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;
using test::close;
using test::raises;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// A x + B u + c with the matrices row by row.
Vector affine(const Vector &A, const Vector &x, const Vector &B, const Vector &u, const Vector &c) {
    Vector out = c;
    for (std::size_t i = 0; i < c.size(); ++i) {
        for (std::size_t j = 0; j < x.size(); ++j) {
            out[i] += A[i * x.size() + j] * x[j];
        }
        for (std::size_t j = 0; j < u.size(); ++j) {
            out[i] += B[i * u.size() + j] * u[j];
        }
    }
    return out;
}

/// A linear system, dense and sparse, evaluates A x + B u + c; its flow composes and its wrong
/// sizes are refused.
void linear_systems_evaluate_their_data() {
    Rng rng(201);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3, m = 1 + t % 2;
        const Vector A = rng.uniform(std::size_t(n * n), -1, 1),
                     B = rng.uniform(std::size_t(n * m), -1, 1),
                     c = rng.uniform(std::size_t(n), -1, 1), x = rng.uniform(std::size_t(n), -1, 1),
                     u = rng.uniform(std::size_t(m), -1, 1);
        const Tensor At = Tensor::from_data(A, {n, n}), Bt = Tensor::from_data(B, {n, m});
        const LinearSys dense(At, Bt, vec(c), std::nullopt);
        const LinearSys sparse(SparseMatrix::from_dense(At), Bt, vec(c), std::nullopt);
        const Vector f = affine(A, x, B, u, c);
        for (const LinearSys *sys : {&dense, &sparse}) {
            check(sys->dim() == n && sys->input_dim() == m && sys->output_dim() == n &&
                      sys->name() == "LinearSys",
                  "linearSys: its dimensions and name");
            check(close(sys->dynamics(vec(x), vec(u)), f), "linearSys: A x + B u + c");
            // the flow of an affine system composes: phi(0.3, phi(0.2, x)) = phi(0.5, x)
            const Tensor half = sys->flow(vec(x), vec(u), 0.2);
            check(close(sys->flow(half, vec(u), 0.3), sys->flow(vec(x), vec(u), 0.5), 1e-9),
                  "contDynamics: the flow composes");
        }
        check(dense.A_sparse() == nullptr && sparse.A_sparse() != nullptr && close(sparse.A(), At),
              "linearSys: the sparse A");
        // without B the input is not there, and the short constructors agree with the long one
        check(close(LinearSys(At).dynamics(vec(x)), affine(A, x, {}, {}, Vector(x.size(), 0.0))),
              "linearSys: x' = A x");
        check(close(LinearSys(At, Bt).dynamics(vec(x), vec(u)),
                    affine(A, x, B, u, Vector(x.size(), 0.0))),
              "linearSys: x' = A x + B u");
        check(close(LinearSys(SparseMatrix::from_dense(At), Bt).dynamics(vec(x), vec(u)),
                    affine(A, x, B, u, Vector(x.size(), 0.0))),
              "linearSys: the sparse x' = A x + B u");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises([] { LinearSys(Tensor::zeros({2, 3})); }, wrong), "linearSys: A not square");
    check(raises(
              [] {
                  LinearSys(SparseMatrix::from_dense(Tensor::zeros({2, 3})), Tensor::zeros({2, 1}));
              },
              wrong),
          "linearSys: a sparse A not square");
    check(raises([] { LinearSys(Tensor::eye(2), Tensor::zeros({3, 1})); }, wrong),
          "linearSys: B with other rows");
}

/// The matrix of a parametric system at p is C + sum_i p_i G_i, with B and c.
void parametric_systems_evaluate_their_matrix() {
    Rng rng(202);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3, h = 1 + t % 3, m = 1;
        const Vector C = rng.uniform(std::size_t(n * n), -1, 1),
                     G = rng.uniform(std::size_t(h * n * n), -0.5, 0.5),
                     B = rng.uniform(std::size_t(n), -1, 1), c = rng.uniform(std::size_t(n), -1, 1),
                     p = rng.uniform(std::size_t(h), -1, 1), x = rng.uniform(std::size_t(n), -1, 1),
                     u = rng.uniform(1, -1, 1);
        const Zonotope A =
            Zonotope::matrix(Tensor::from_data(C, {n, n}), Tensor::from_data(G, {h, n, n}));
        const LinParamSys sys(A, Tensor::from_data(B, {n, m}), vec(c), ParamType::varying);
        check(sys.dim() == n && sys.input_dim() == m && sys.type() == ParamType::varying,
              "linParamSys: its dimensions and type");
        // the matrix at p, computed here
        Vector matrix = C;
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            for (std::size_t k = 0; k < p.size(); ++k) {
                matrix[i] += p[k] * G[k * matrix.size() + i];
            }
        }
        check(close(sys.at(vec(p)).dynamics(vec(x), vec(u)), affine(matrix, x, B, u, c)),
              "linParamSys: (C + sum p_i G_i) x + B u + c");
        // without B and c
        const LinParamSys plain(A);
        check(plain.type() == ParamType::constant && !plain.B() && plain.input_dim() == 0 &&
                  close(plain.c(), Vector(std::size_t(n), 0.0)),
              "linParamSys: no input, no offset");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    const auto square = [] { return Zonotope::matrix(Tensor::eye(2), Tensor::zeros({1, 2, 2})); };
    check(raises([] { LinParamSys(Zonotope(vec({0, 0}), Tensor::eye(2))); }, wrong),
          "linParamSys: A not a matrix zonotope");
    check(raises([&] { LinParamSys(square(), Tensor::zeros({3, 1})); }, wrong),
          "linParamSys: B with other rows");
    check(raises([&] { LinParamSys(square(), std::nullopt, vec({1})); }, wrong),
          "linParamSys: c of another size");
}

/// f, g and h of a differential-algebraic system are those given, with their derivatives.
void das_systems_evaluate_their_equations() {
    Rng rng(203);
    const auto f = [](const std::vector<Expr> &x, const std::vector<Expr> &y,
                      const std::vector<Expr> &u) {
        return std::vector<Expr>{x[1] * y[0] + u[0], sin(x[0]) - y[0]};
    };
    const auto g = [](const std::vector<Expr> &x, const std::vector<Expr> &y,
                      const std::vector<Expr> &u) {
        return std::vector<Expr>{y[0] * y[0] - x[0] * u[0]};
    };
    const NonlinDASys sys(f, g, 2, 1, 1);
    const auto h = [](const std::vector<Expr> &x, const std::vector<Expr> &y,
                      const std::vector<Expr> &) { return std::vector<Expr>{x[0] + 2 * y[0]}; };
    const NonlinDASys with(f, g, 2, 1, 1, h, 1);
    check(sys.dim() == 2 && sys.input_dim() == 1 && sys.constraint_dim() == 1 &&
              !sys.has_output_equation() && with.has_output_equation(),
          "nonlinDASys: its dimensions and output equation");
    // on random points
    for (int t = 0; t < 8; ++t) {
        const Vector x = rng.uniform(2, -2, 2), y = rng.uniform(1, -2, 2),
                     u = rng.uniform(1, -2, 2);
        check(close(sys.dynamics(vec(x), vec(y), vec(u)),
                    Vector{x[1] * y[0] + u[0], std::sin(x[0]) - y[0]}),
              "nonlinDASys: f as given");
        check(close(sys.constraints(vec(x), vec(y), vec(u)), Vector{y[0] * y[0] - x[0] * u[0]}),
              "nonlinDASys: g as given");
        const auto [Jf, Jg] = sys.jacobian(vec(x), vec(y), vec(u));
        check(close(Jf.x, Vector{0, y[0], std::cos(x[0]), 0}) && close(Jf.y, Vector{x[1], -1}) &&
                  close(Jf.u, Vector{1, 0}) && close(Jg.x, Vector{-u[0], 0}) &&
                  close(Jg.y, Vector{2 * y[0]}) && close(Jg.u, Vector{-x[0]}),
              "nonlinDASys: the Jacobian of (f, g)");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises([&] { NonlinDASys(f, g, 0, 1, 1); }, wrong), "nonlinDASys: no state");
    check(raises([&] { NonlinDASys(f, g, 2, 1, 0); }, wrong), "nonlinDASys: no constraint");
    check(raises([&] { NonlinDASys(f, g, 3, 1, 1); }, wrong),
          "nonlinDASys: f of another size than n");
}

/// The closed loop is x' = f(x, (u_nn, w)) with u_nn held: its derivative is 0.
void network_systems_extend_the_plant() {
    Rng rng(204);
    const NonlinearSys plant(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1] + u[1], x[0] * u[0]};
        },
        2, 2);
    const nn::NeuralNetwork net({{Tensor({{0.5, -0.25}}), Tensor({0.1})}, nn::Tanh()});
    const NeurNetContrSys sys(plant, net, 0.1);
    check(sys.dim() == 2 && sys.input_dim() == 1 && sys.num_controls() == 1 &&
              sys.num_external_inputs() == 1 && sys.dt() == 0.1 && sys.closed_loop().dim() == 3 &&
              sys.closed_loop().input_dim() == 1 && sys.plant().isequal(plant) &&
              sys.network().output_dim() == 1,
          "neurNetContrSys: its dimensions and parts");
    // the closed loop on random points
    for (int t = 0; t < 8; ++t) {
        const Vector z = rng.uniform(3, -2, 2), w = rng.uniform(1, -2, 2);
        check(
            close(sys.closed_loop().dynamics(vec(z), vec(w)), Vector{z[1] + w[0], z[0] * z[2], 0}),
            "neurNetContrSys: the plant with the held output");
    }
    // sizes that do not fit
    const Error::Id wrong = Error::wrong_input_in_constructor;
    check(raises([&] { NeurNetContrSys(plant, net, 0.0); }, wrong),
          "neurNetContrSys: a period of 0");
    const nn::NeuralNetwork three({{Tensor({{1, 1, 1}}), Tensor({0.0})}, nn::Tanh()});
    check(raises([&] { NeurNetContrSys(plant, three, 0.1); }, wrong),
          "neurNetContrSys: a network of another input size");
    const nn::NeuralNetwork many(
        {{Tensor({{1, 1}, {1, 1}, {1, 1}}), Tensor({0.0, 0.0, 0.0})}, nn::Tanh()});
    check(raises([&] { NeurNetContrSys(plant, many, 0.1); }, wrong),
          "neurNetContrSys: more outputs than inputs of the plant");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    linear_systems_evaluate_their_data();
    parametric_systems_evaluate_their_matrix();
    das_systems_evaluate_their_equations();
    network_systems_extend_the_plant();
    return test::finish("dynamics constructors");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
