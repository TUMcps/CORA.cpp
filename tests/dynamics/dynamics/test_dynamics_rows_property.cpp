// test_dynamics_rows_property - systems of the other classes on random data, and what they print
//
// A system keeps the data of its definition: the noise of a probabilistic linear system adds the
// covariance C C' t where A = 0, a parametric system is f at the parameters, a discrete-time system
// steps by its equations, an autoregressive model recurses over its lags, a parallel automaton
// numbers the tuples of its components with the first one fastest. What a system prints names its
// class and sizes and has one equation per state, constraint or output.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger, Laura Luetzow, Tobias Ladner
// CORA: contDynamics/@linProbSys/linProbSys.m
// CORA: contDynamics/@nonlinParamSys/nonlinParamSys.m
// CORA: contDynamics/@linearSysDT/linearSysDT.m
// CORA: contDynamics/@linearARX/linearARX.m
// CORA: contDynamics/@nonlinearARX/nonlinearARX.m
// CORA: contDynamics/@nonlinearSysDT/nonlinearSysDT.m
// CORA: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m
// CORA: contDynamics/@neurNetContrSys/display.m
// CORA: contDynamics/@nonlinDASys/display.m
// CORA: contDynamics/@nonlinDASys/getPrintSystemInfo.m
// CORA: contDynamics/@nonlinearARX/display.m
// CORA: contDynamics/@nonlinearARX/getPrintSystemInfo.m
// CORA: contDynamics/@nonlinearSys/getPrintSystemInfo.m
// CORA: contDynamics/@nonlinearSysDT/getPrintSystemInfo.m
// PROPERTY: contDynamics/@linProbSys/linProbSys.m
// PROPERTY: contDynamics/@nonlinParamSys/nonlinParamSys.m
// PROPERTY: contDynamics/@linearSysDT/linearSysDT.m
// PROPERTY: contDynamics/@linearARX/linearARX.m
// PROPERTY: contDynamics/@nonlinearARX/nonlinearARX.m
// PROPERTY: contDynamics/@nonlinearSysDT/nonlinearSysDT.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m
// PROPERTY: contDynamics/@neurNetContrSys/display.m
// PROPERTY: contDynamics/@nonlinDASys/display.m
// PROPERTY: contDynamics/@nonlinDASys/getPrintSystemInfo.m
// PROPERTY: contDynamics/@nonlinearARX/display.m
// PROPERTY: contDynamics/@nonlinearARX/getPrintSystemInfo.m
// PROPERTY: contDynamics/@nonlinearSys/getPrintSystemInfo.m
// PROPERTY: contDynamics/@nonlinearSysDT/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/polytope/polytope.h"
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

/// out_i = sum_j M_ij x_j, M row by row, added to out.
void add(Vector &out, const Vector &M, const Vector &x) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t j = 0; j < x.size(); ++j) {
            out[i] += M[i * x.size() + j] * x[j];
        }
    }
}

/// x' = Ax + Bu + Cw: the matrices are kept; with A = 0 the noise adds C C' t.
void noisy_systems_keep_their_matrices() {
    Rng rng(111);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3, q = 1 + t % 2;
        const Vector C = rng.uniform(std::size_t(n * q), -1, 1),
                     A = rng.uniform(std::size_t(n * n), -1, 1),
                     B = rng.uniform(std::size_t(n), -1, 1), x = rng.uniform(std::size_t(n), -1, 1),
                     u = rng.uniform(1, -1, 1);
        const Tensor Ct = Tensor::from_data(C, {n, q});
        const LinProbSys sys(Tensor::from_data(A, {n, n}), Tensor::from_data(B, {n, 1}), Ct);
        check(sys.dim() == n && sys.input_dim() == 1 && close(sys.C(), Ct),
              "linProbSys: its matrices");
        Vector f(std::size_t(n), 0.0);
        add(f, A, x);
        // the input part of the flow
        add(f, B, u);
        check(close(sys.linear_sys().dynamics(vec(x), vec(u)), f), "linProbSys: A x + B u");
        const double time = rng.uniform(0.1, 2.0);
        const LinProbSys drift(Tensor::zeros({n, n}), std::nullopt, Ct);
        check(close(drift.noise_covariance(time), Ct.matmul(Ct.matrix_transpose()) * time, 1e-9),
              "linProbSys: the noise covariance");
        check(close(LinProbSys(Tensor::zeros({n, n})).C(), Tensor::eye(n)),
              "linProbSys: the identity by default");
    }
    check(raises([] { LinProbSys(Tensor::zeros({2, 3})); }, Error::wrong_input_in_constructor),
          "linProbSys: A not square");
}

/// A parametric system at p is f at p.
void parametric_systems_are_f_at_the_parameters() {
    Rng rng(112);
    const ParamVectorField f = [](const std::vector<Expr> &x, const std::vector<Expr> &u,
                                  const std::vector<Expr> &p) {
        return std::vector<Expr>{p[0] * x[1] + u[0], p[1] * sin(x[0])};
    };
    const NonlinParamSys sys(f, 2, 1, 2);
    check(sys.dim() == 2 && sys.input_dim() == 1 && sys.param_dim() == 2 &&
              sys.type() == ParamType::constant && !sys.has_output_equation(),
          "nonlinParamSys: its dimensions");
    for (int t = 0; t < 8; ++t) {
        const Vector x = rng.uniform(2, -2, 2), u = rng.uniform(1, -2, 2),
                     p = rng.uniform(2, -2, 2);
        check(close(sys.at(vec(p)).dynamics(vec(x), vec(u)),
                    Vector{p[0] * x[1] + u[0], p[1] * std::sin(x[0])}),
              "nonlinParamSys: f at p");
    }
    check(raises([&] { NonlinParamSys(f, 3, 1, 2); }, Error::wrong_input_in_constructor),
          "nonlinParamSys: f of another size");
}

/// The first step of a discrete-time system is its equations, linear and nonlinear.
void discrete_systems_step_by_their_equations() {
    Rng rng(113);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 1 + t % 3;
        const Vector A = rng.uniform(std::size_t(n * n), -1, 1),
                     B = rng.uniform(std::size_t(n), -1, 1), c = rng.uniform(std::size_t(n), -1, 1),
                     C = rng.uniform(std::size_t(n), -1, 1), x = rng.uniform(std::size_t(n), -1, 1),
                     u = rng.uniform(1, -1, 1);
        const LinearSysDT sys(Tensor::from_data(A, {n, n}), Tensor::from_data(B, {n, 1}), vec(c),
                              Tensor::from_data(C, {1, n}), std::nullopt, std::nullopt,
                              std::nullopt, std::nullopt, 0.1);
        Vector next = c, y(1, 0.0);
        add(next, A, x);
        add(next, B, u);
        // the output of the state before the step
        add(y, C, x);
        const Trajectory T = sys.simulate(Tensor::from_data(x, {1, n}), 0.1,
                                          Tensor::from_data({u[0], u[0]}, {2, 1}));
        check(sys.dim() == n && sys.output_dim() == 1 && sys.time_step() == 0.1,
              "linearSysDT: its dimensions");
        check(close(T.x()->slice(2, 1, 2), next, 1e-12) && close(T.y()->slice(2, 0, 1), y, 1e-12),
              "linearSysDT: A x + B u + c and C x");
        // the nonlinear system of the same map with a sine
        const NonlinearSysDT other(
            [](const std::vector<Expr> &z) { return std::vector<Expr>{sin(z[0]) + 0.5 * z[0]}; }, 1,
            0.25);
        check(other.dim() == 1 && other.time_step() == 0.25 &&
                  close(other.next_state(vec({x[0]})), Vector{std::sin(x[0]) + 0.5 * x[0]}),
              "nonlinearSysDT: f");
    }
}

/// y(k) = sum_i A_i y(k-i) + sum_j B_j u(k-j), for a linear and for a nonlinear model.
void autoregressive_models_recurse() {
    Rng rng(114);
    for (int t = 0; t < 6; ++t) {
        const std::size_t p = std::size_t(1 + t % 3), K = p + 4;
        const Vector a = rng.uniform(p, -0.5, 0.5), b = rng.uniform(p + 1, -1, 1),
                     y0 = rng.uniform(p, -1, 1), u = rng.uniform(K, -1, 1);
        const LinearARX sys(Tensor::from_data(a, {int64_t(p), 1, 1}),
                            Tensor::from_data(b, {int64_t(p) + 1, 1, 1}), 0.5);
        check(sys.order() == int64_t(p) && sys.output_dim() == 1 && sys.input_dim() == 1,
              "linearARX: its dimensions");
        const double t_final = 0.5 * double(K - 1);
        const Vector y = sys.simulate(Tensor::from_data(y0, {int64_t(p), 1}), t_final,
                                      Tensor::from_data(u, {int64_t(K), 1}))
                             .y()
                             ->data();
        bool recursion = y.size() == K;
        // every output after the given ones
        for (std::size_t k = p; recursion && k < K; ++k) {
            double want = 0;
            for (std::size_t i = 0; i < p; ++i) {
                want += a[i] * y[k - 1 - i];
            }
            for (std::size_t j = 0; j <= p; ++j) {
                want += b[j] * u[k - j];
            }
            recursion = close(y[k], want, 1e-12);
        }
        check(recursion, "linearARX: the recursion");
        // y(k) = w y(k-1)^2 + u(k)
        const double w = a[0];
        const NonlinearARX quad(
            [w](const std::vector<Expr> &past, const std::vector<Expr> &in) {
                // the window is oldest first: in = (u(k-1), u(k))
                return std::vector<Expr>{w * past[0] * past[0] + in[1]};
            },
            1, 1, 1, 0.5);
        check(quad.order() == 1 && quad.output_dim() == 1 && quad.input_dim() == 1,
              "nonlinearARX: its dimensions");
        const Vector z = quad.simulate(Tensor::from_data({y0[0]}, {1, 1}), t_final,
                                       Tensor::from_data(u, {int64_t(K), 1}))
                             .y()
                             ->data();
        bool squares = z.size() == K;
        for (std::size_t k = 1; squares && k < K; ++k) {
            squares = close(z[k], w * z[k - 1] * z[k - 1] + u[k], 1e-12);
        }
        check(squares, "nonlinearARX: the recursion");
    }
}

/// The tuples are numbered with component 0 the fastest; each component keeps its states.
void parallel_automata_number_their_tuples() {
    Rng rng(115);
    for (int t = 0; t < 6; ++t) {
        std::vector<HybridAutomaton> components;
        std::vector<int64_t> counts;
        for (int i = 0; i < 2 + t % 2; ++i) {
            counts.push_back(1 + int64_t(rng.uniform(0, 3.0)));
            std::vector<Location> locations;
            locations.reserve(std::size_t(counts.back()));
            for (int64_t k = 0; k < counts.back(); ++k) {
                locations.emplace_back("l" + std::to_string(k), Polytope::inf(1),
                                       std::vector<Transition>{},
                                       LinearSys(Tensor::eye(1) * double(k)));
            }
            components.emplace_back("c" + std::to_string(i), locations);
        }
        // no input of a component is bound to another
        const std::vector<std::vector<InputBind>> binds(components.size());
        const ParallelHybridAutomaton P("p", components, binds);
        check(P.components().size() == counts.size(), "parallelHybridAutomaton: its components");
        std::vector<int64_t> tuple;
        int64_t index = 0, weight = 1;
        for (const int64_t c : counts) {
            tuple.push_back(int64_t(rng.uniform(0, double(c))) % c);
            index += tuple.back() * weight;
            weight *= c;
        }
        check(P.location_index(tuple) == index, "parallelHybridAutomaton: the tuple's number");
        const Location product = P.location_product(tuple);
        check(product.dim() == int64_t(counts.size()),
              "parallelHybridAutomaton: a state per component");
    }
}

/// The JSON of a system names its class and sizes and has its equations.
void names_sizes(const Json &j, const std::string &type, const std::string &sizes,
                 const std::vector<std::string> &fields) {
    check(j.at("type").text == type, type + ": the class");
    check(j.at("summary").text == sizes, type + ": the sizes");
    for (const std::string &field : fields) {
        check(j.at("fields").find(field) != nullptr, type + ": the equation " + field);
    }
}

/// What the systems print for random sizes.
void systems_print_their_equations() {
    for (int t = 0; t < 4; ++t) {
        const int64_t n = 1 + t % 3, m = t % 2;
        const std::string inputs = std::to_string(m) + (m == 1 ? " input, " : " inputs, ");
        const std::string states = std::to_string(n) + (n == 1 ? " state, " : " states, ");
        const std::string outputs = std::to_string(n) + (n == 1 ? " output" : " outputs");
        const auto f = [n](const std::vector<Expr> &x, const std::vector<Expr> &) {
            std::vector<Expr> out;
            out.reserve(std::size_t(n));
            for (int64_t i = 0; i < n; ++i) {
                out.push_back(x[std::size_t((i + 1) % n)] * double(i + 2));
            }
            return out;
        };
        // the names of the equations
        std::vector<std::string> xs, ys;
        for (int64_t i = 0; i < n; ++i) {
            xs.push_back("x" + std::to_string(i + 1) + "'");
            ys.push_back("y" + std::to_string(i + 1) + "(k)");
        }
        const NonlinearSys continuous(f, n, m);
        const Json j = Json::parse(to_json(continuous));
        names_sizes(j, "NonlinearSys", states + inputs + outputs, xs);
        check(j.at("fields").at(xs[0]).text.find("x" + std::to_string(1 % n + 1) + "*2") !=
                  std::string::npos,
              "NonlinearSys: the right-hand side");
        // the printed text of every system
        const Json d = Json::parse(to_json(NonlinearSysDT(f, n, m, 0.1)));
        check(d.at("type").text == "NonlinearSysDT" &&
                  d.at("summary").text == states + inputs + outputs,
              "NonlinearSysDT: the class and the sizes");
        const Json a = Json::parse(to_json(NonlinearARX(f, n, m, 1, 0.1)));
        check(a.at("type").text == "NonlinearARX", "NonlinearARX: the class");
        for (const std::string &y : ys) {
            check(a.at("fields").find(y) != nullptr, "NonlinearARX: the equation " + y);
        }
        const std::string text = display(continuous);
        check(text.find("NonlinearSys (" + std::to_string(n) + " state") == 0 &&
                  text.find(xs.back()) != std::string::npos,
              "NonlinearSys: the text");
    }
    // a differential-algebraic and a network-controlled system
    const auto f = [](const std::vector<Expr> &x, const std::vector<Expr> &y,
                      const std::vector<Expr> &) { return std::vector<Expr>{y[0] - x[0]}; };
    const auto g = [](const std::vector<Expr> &x, const std::vector<Expr> &y,
                      const std::vector<Expr> &) { return std::vector<Expr>{y[0] - 3 * x[0]}; };
    const Json das = Json::parse(to_json(NonlinDASys(f, g, 1, 0, 1)));
    names_sizes(das, "NonlinDASys", "1 state, 0 inputs, 1 output", {"x1'", "g1", "algebraic"});
    check(display(NonlinDASys(f, g, 1, 0, 1)).find("3*x1") != std::string::npos,
          "NonlinDASys: the constraint in the text");
    const NonlinearSys plant(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{u[0] - x[0]};
        },
        1, 1);
    const NeurNetContrSys closed(
        plant, nn::NeuralNetwork({{Tensor({{0.5}}), Tensor({0.0})}, nn::Tanh()}), 0.2);
    const Json c = Json::parse(to_json(closed));
    check(c.at("type").text == "NeurNetContrSys" && c.at("fields").find("plant") != nullptr &&
              c.at("fields").find("nn") != nullptr && c.at("fields").at("dt").number() == 0.2,
          "NeurNetContrSys: the plant, the network and the period");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    noisy_systems_keep_their_matrices();
    parametric_systems_are_f_at_the_parameters();
    discrete_systems_step_by_their_equations();
    autoregressive_models_recurse();
    parallel_automata_number_their_tuples();
    systems_print_their_equations();
    return test::finish("dynamics rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
