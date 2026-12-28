// test_lean_nonlinear_sys_dt_reach - the reachable sets of nonlinear discrete-time and ARX systems
//
// NonlinearSysDT::reach and post from a zonotope and from a polynomial zonotope, and
// NonlinearARX::reach, against the oracle's nonlinearSysDT.reach, reachPoly and nonlinearARX.reach
// (NonlinearSysDT.reachFloat, reachPolyFloat and NonlinearARX.reachFloat, which hold every run),
// bit for bit: every set and every error, at the tensor orders 2 and 3, with and without inputs,
// with sets that the order reduces and with sets that it does not. The fields have products,
// powers, a quotient, a root and the elementary functions, so that the Hessians have entries that
// are identically 0, constant and neither; one field is affine, which has no third derivatives.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSysDT/reach.m
// ORACLE: contDynamics/@nonlinearSysDT/post.m
// ORACLE: contDynamics/@nonlinearSysDT/linReach.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_linearize.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_linError_mixed_noInt.m
// ORACLE: contDynamics/@nonlinearSysDT/private/priv_linError_thirdOrder.m
// ORACLE: contDynamics/@nonlinearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// A field with its dimensions, and the center and the radius of its start sets.
struct Field {
    std::string name;
    InputVectorField f;
    int64_t n, m;
    std::vector<double> center;
    double radius;
};

/// The fields of the test.
std::vector<Field> aux_fields() {
    return {
        {"pendulum",
         [](const Vars &x, const Vars &u) {
             return Vars{x[0] + 0.1 * x[1] + 0.05 * u[0], x[1] - 0.1 * sin(x[0]) * u[1]};
         },
         2,
         2,
         {1.0, 0.5},
         0.1},
        // products and a power, without inputs
        {"products",
         [](const Vars &x, const Vars &) {
             return Vars{x[0] * (1.0 - 0.1 * x[1]), x[1] + 0.1 * pow(x[0], 3) * x[2],
                         0.9 * x[2] + 0.1 * x[0] * x[1]};
         },
         3,
         0,
         {0.5, -0.25, 0.75},
         0.2},
        {"tank",
         [](const Vars &x, const Vars &u) {
             return Vars{x[0] + 0.1 * u[0] - 0.05 * sqrt(x[0]), x[1] + 0.05 * x[0] / x[1]};
         },
         2,
         1,
         {3.0, 4.0},
         0.125},
        // the elementary functions
        {"functions",
         [](const Vars &x, const Vars &u) {
             return Vars{0.5 * x[0] + 0.1 * exp(-x[1]) * u[0],
                         0.25 * log(x[0] + 2.0) + 0.1 * cos(x[1] * x[2]),
                         tan(0.5 * x[2]) + 0.1 * atan(x[0] * x[1]) - 0.2 * u[0]};
         },
         3,
         1,
         {0.5, 0.25, -0.5},
         0.1},
        // one nonlinear component, whose quadratic map CORA encloses by a box
        {"affine",
         [](const Vars &x, const Vars &u) { return Vars{0.5 * x[0] + x[1] + u[0], 0.25 * x[1]}; },
         2,
         1,
         {1.0, -1.0},
         0.5},
        {"scalar",
         [](const Vars &x, const Vars &) { return Vars{0.8 * x[0] * x[0] + 0.1}; },
         1,
         0,
         {0.4},
         0.1},
    };
}

/// The variables from .. from + count.
Vars aux_vars(int64_t from, int64_t count) {
    Vars out;
    for (int64_t i = 0; i < count; ++i) {
        out.push_back(Expr::var(int(from + i)));
    }
    return out;
}

/// The trees of f over n states and m inputs.
Json aux_trees(const InputVectorField &f, int64_t n, int64_t m) {
    Json out = Json::array();
    for (const Expr &e : f(aux_vars(0, n), aux_vars(n, m))) {
        out.push(
            Json::parse(e.to_json(int(n), [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    return out;
}

/// The options as the fields of a request.
void aux_set_options(Json &j, const alg::DiscreteLinearization &alg) {
    j.set("tensorOrder", int64_t(alg.tensor_order))
        .set("errorOrder", int64_t(alg.error_order))
        .set("zonotopeOrder", int64_t(alg.zonotope_order));
}

/// A start set of the field: its center and random generators inside its radius.
Zonotope aux_start(const Field &F, oracle::Random &rnd, int64_t generators) {
    Tensor G = rnd.matrix(generators, F.n);
    const Tensor sum = G.abs().sum(0);
    G = G.divide(sum.expand_dims(0)) * F.radius;
    return Zonotope(Tensor::from_data(F.center, {F.n}), G);
}

/// An input set, off the origin; none without inputs.
std::optional<Zonotope> aux_inputs(const Field &F, oracle::Random &rnd) {
    if (F.m == 0) {
        return std::nullopt;
    }
    return Zonotope(rnd.point(F.m) * 0.1, rnd.matrix(2, F.m) * 0.05);
}

template <class S>
using LeanOf = std::conditional_t<std::is_same_v<S, Zonotope>, lean::Zonotope, lean::PolyZonotope>;

/// reach and post of the field from X0 against the oracle.
template <class S>
void aux_reach(const std::string &at, const Field &F, const S &X0, const std::optional<Zonotope> &U,
               const alg::DiscreteLinearization &alg, int64_t steps) {
    const std::string dt = cora::lean::dtype();
    const NonlinearSysDT sys(F.f, F.n, F.m, 0.1);
    Json j = Json::object();
    j.set("op", std::is_same_v<S, Zonotope> ? "nonlinearSysDT.reach" : "nonlinearSysDT.reachPoly")
        .set("dtype", dt)
        .set("n", F.n)
        .set("m", F.m)
        .set("f", aux_trees(F.f, F.n, F.m))
        .set("X0", LeanOf<S>(X0).to_json())
        .set("steps", steps);
    aux_set_options(j, alg);
    if (U) {
        j.set("U", lean::Zonotope(*U).to_json());
    }
    const Json reply = cora::lean::call(j);
    // the same run in CORA.cpp
    ReachProblem<S> problem;
    problem.initial_set = X0;
    problem.input_set = U;
    problem.t_final = double(steps) * 0.1;
    const ReachSet<S> R = sys.reach(problem, alg);
    test::check(int64_t(R.time_point.size()) == steps + 1, at + ": a set per time point");
    for (std::size_t k = 0; k < std::size_t(steps); ++k) {
        const std::string what = at + ", step " + std::to_string(k + 1);
        test::check(
            oracle::agree(what, R.time_point[k + 1], LeanOf<S>::from_json(dt, reply.at("R")[k])),
            what);
        test::check(oracle::agree(what + " error", R.error[k + 1],
                                  lean::Zonotope::from_json(dt, reply.at("error")[k])),
                    what + ": the error");
    }
    // post is one step of it
    const auto [next, error] = sys.post(X0, U, alg);
    test::check(oracle::agree(at + " post", next, LeanOf<S>::from_json(dt, reply.at("R")[0])) &&
                    oracle::agree(at + " post error", error,
                                  lean::Zonotope::from_json(dt, reply.at("error")[0])),
                at + ": post");
}

/// Every field with the options.
void aux_fields_against_oracle(oracle::Random &rnd, bool poly) {
    for (const Field &F : aux_fields()) {
        for (const int order : {2, 3}) {
            // a large order reduces nothing, a small one does at every step
            for (const int rho : {50, 4}) {
                const alg::DiscreteLinearization alg{
                    .zonotope_order = rho, .tensor_order = order, .error_order = rho == 4 ? 1 : 3};
                const std::string at = F.name + ", tensor order " + std::to_string(order) +
                                       ", order " + std::to_string(rho) + (poly ? ", poly" : "");
                const Zonotope X0 = aux_start(F, rnd, F.n + 1);
                const std::optional<Zonotope> U = aux_inputs(F, rnd);
                const int64_t steps = rho == 4 ? 4 : 2;
                if (poly) {
                    // squares and mixed products of the factors, and independent generators
                    const Tensor G = X0.generators() * 0.25;
                    Exponents E(std::size_t(F.n + 1), std::vector<int>{0, 0});
                    for (std::size_t i = 0; i < E.size(); ++i) {
                        E[i] = {int(i % 3), int(1 + i % 2)};
                    }
                    const PolyZonotope P(X0.center(), G, X0.generators() * 0.5, E, {3, 7});
                    aux_reach(at, F, P, U, alg, steps);
                } else {
                    aux_reach(at, F, X0, U, alg, steps);
                }
            }
        }
    }
}

/// NonlinearARX::reach for q outputs, m inputs and the order p.
void aux_arx(oracle::Random &rnd, int64_t q, int64_t m, int64_t p, int order, bool sets) {
    const InputVectorField f = [q, m, p](const Vars &y, const Vars &u) {
        Vars out;
        for (int64_t i = 0; i < q; ++i) {
            // the newest and the oldest output, and the newest and the oldest input
            const Expr &now = y[std::size_t((p - 1) * q + i)], &old = y[std::size_t(q - 1 - i)];
            Expr e = 0.5 * now - 0.1 * old * old * now + 0.1 * sin(old);
            if (m > 0) {
                e = e + u[std::size_t(p * m)] + 0.2 * u[0] * now;
            }
            out.push_back(e);
        }
        return out;
    };
    // the system with sets for its first outputs
    const int64_t K = p + 4;
    const NonlinearARX sys(f, q, m, p, 0.1);
    const Zonotope Y0(rnd.point(p * q) * 0.5, rnd.matrix(p * q, p * q) * 0.05);
    const alg::DiscreteLinearization alg{.zonotope_order = 6, .tensor_order = order};
    ReachProblem<> problem;
    problem.initial_set = Y0;
    problem.t_final = double(K - 1) * 0.1;
    Json j = Json::object();
    j.set("op", "nonlinearARX.reach")
        .set("dtype", cora::lean::dtype())
        .set("p", p)
        .set("m", m)
        .set("f", aux_trees(f, p * q, (p + 1) * m))
        .set("Y0", lean::Zonotope(Y0).to_json())
        .set("K", K);
    aux_set_options(j, alg);
    if (m > 0 && sets) {
        const Tensor u = rnd.matrix(K, m) * 0.25;
        const Zonotope U(rnd.point(m) * 0.1, rnd.matrix(2, m) * 0.05);
        problem.input = u;
        // and its input set
        problem.input_set = U;
        j.set("u", lean::Tensor(u).to_json()).set("U", lean::Zonotope(U).to_json());
    }
    const ReachSet<> Y = sys.reach(problem, alg);
    const Json reply = cora::lean::call(j);
    const std::string at = "arx q" + std::to_string(q) + " m" + std::to_string(m) + " p" +
                           std::to_string(p) + ", tensor order " + std::to_string(order);
    test::check(int64_t(Y.time_point.size()) == K && int64_t(reply.at("Y").size()) == K,
                at + ": a set per time point");
    for (std::size_t k = 0; k < Y.time_point.size(); ++k) {
        const std::string what = at + ", output " + std::to_string(k);
        test::check(oracle::agree(what, Y.time_point[k],
                                  lean::Zonotope::from_json(cora::lean::dtype(), reply.at("Y")[k])),
                    what);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nonlinearSysDT.reach")) {
        return 0;
    }
    oracle::run("nonlinearSysDT.reach",
                [](oracle::Random &rnd) { aux_fields_against_oracle(rnd, false); });
    oracle::run("nonlinearSysDT.reachPoly",
                [](oracle::Random &rnd) { aux_fields_against_oracle(rnd, true); });
    oracle::run("nonlinearARX.reach", [](oracle::Random &rnd) {
        for (const int order : {2, 3}) {
            aux_arx(rnd, 1, 1, 2, order, true);
            aux_arx(rnd, 2, 1, 1, order, true);
            aux_arx(rnd, 2, 2, 2, order, true);
            aux_arx(rnd, 1, 0, 3, order, false);
            // inputs without a set and a signal: 0
            aux_arx(rnd, 1, 1, 2, order, false);
        }
    });
    return test::finish("lean nonlinear_sys_dt reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
