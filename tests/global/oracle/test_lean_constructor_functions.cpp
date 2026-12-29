// test_lean_constructor_functions - the constructors of the systems given by functions
//
// CORA.cpp keeps the expressions of the functions. Each request holds their trees, the sizes and
// one point, the reply the sizes and the values of the trees at the point (`<class>.build`,
// CORALean's NonlinearSysDT.simulateDynExpr): CORA.cpp's object of the same functions has the
// same sizes and gives the same values bit for bit. A certificate of the kind `constructor`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSysDT/nonlinearSysDT.m [constructor]
// ORACLE: contDynamics/@nonlinearARX/nonlinearARX.m [constructor]
// ORACLE: contDynamics/@nonlinDASys/nonlinDASys.m [constructor]
// ORACLE: contDynamics/@nonlinParamSys/nonlinParamSys.m [constructor]
// ORACLE: hybridDynamics/@nonlinearReset/nonlinearReset.m [constructor]
// ORACLE: contSet/@levelSet/levelSet.m [constructor]
// ORACLE: contDynamics/@neurNetContrSys/neurNetContrSys.m [constructor]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;
using tensor::Expr;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The variables from, ..., from + count - 1.
Vars aux_vars(int64_t from, int64_t count) {
    Vars out;
    for (int64_t i = 0; i < count; ++i) {
        out.push_back(Expr::var(int(from + i)));
    }
    return out;
}

/// The trees of the expressions, the variables from `states` on the inputs.
Json aux_trees(const Vars &f, int64_t states) {
    Json out = Json::array();
    for (const Expr &e : f) {
        out.push(
            Json::parse(e.to_json(int(states), [](double v) { return lean::Tensor::encode(v); })));
    }
    return out;
}

/// The reply of `<op>` for the trees f (and g) of n states and m inputs at (x, u).
lean::Reply aux_build(const char *op, int64_t n, int64_t m, const Vars &f, const Vars &g,
                      const Tensor &x, const Tensor &u) {
    const auto trees = [n](const char *key, const Vars &e) {
        return lean::Operand{key, lean::Wire(aux_trees(e, n), oracle::dtype())};
    };
    const lean::Operand states{"n", n}, inputs{"m", m};
    const lean::Operand at{"x", lean::Tensor(x.expand_dims(-1))};
    const lean::Operand with{"u", lean::Tensor(u.expand_dims(-1))};
    lean::Reply reply =
        g.empty() ? lean::ask(op, {states, inputs, trees("f", f), at, with})
                  : lean::ask(op, {states, inputs, trees("f", f), trees("g", g), at, with});
    test::check(reply.get<int64_t>("n") == n && reply.get<int64_t>("m") == m,
                std::string(op) + ": the sizes");
    return reply;
}

/// CORA.cpp's values against the box `key` of the reply, which at nearest is a point.
void aux_same_values(const std::string &what, const Tensor &mine, const lean::Reply &reply,
                     const char *key) {
    const lean::Reply box = reply.member(key);
    oracle::same(what, mine.reshape({mine.numel()}), box, "inf");
    oracle::same(what, mine.reshape({mine.numel()}), box, "sup");
}

Vars aux_field(const Vars &x, const Vars &u) {
    return {x[0] + 0.1 * x[1] * x[0] + u[0], sin(x[0]) - x[1] * x[1]};
}

Vars aux_output(const Vars &x, const Vars &u) { return {x[0] * x[1] + 0.3 * u[0]}; }

void aux_discrete(oracle::Random &rnd) {
    const NonlinearSysDT sys(aux_field, 2, 1, 0.1, aux_output, 1);
    test::check(sys.dim() == 2 && sys.input_dim() == 1 && sys.output_dim() == 1,
                "nonlinearSysDT: the sizes");
    const Tensor x = rnd.point(2), u = rnd.point(1);
    const Vars xs = aux_vars(0, 2), us = aux_vars(2, 1);
    const lean::Reply reply =
        aux_build("nonlinearSysDT.build", 2, 1, aux_field(xs, us), aux_output(xs, us), x, u);
    aux_same_values("nonlinearSysDT: f", sys.next_state(x, u), reply, "y");
    aux_same_values("nonlinearSysDT: g", sys.output(x, u), reply, "z");
}

/// One output, one input, two lags: the window y(k-2), y(k-1) and u(k-2), u(k-1), u(k).
Vars aux_lags(const Vars &y, const Vars &u) {
    return {0.5 * y[1] - 0.1 * y[0] * y[0] * y[1] + sin(y[0]) + u[2] + 0.2 * u[0]};
}

void aux_arx(oracle::Random &rnd) {
    const NonlinearARX sys(aux_lags, 1, 1, 2, 0.1);
    test::check(sys.order() == 2 && sys.output_dim() == 1 && sys.input_dim() == 1,
                "nonlinearARX: the sizes");
    const Tensor y = rnd.point(2), u = rnd.point(3);
    const lean::Reply reply =
        aux_build("nonlinearARX.build", 2, 3, aux_lags(aux_vars(0, 2), aux_vars(2, 3)), {}, y, u);
    aux_same_values("nonlinearARX: f", sys.equation().dynamics(y, u), reply, "y");
}

Vars aux_dynamics(const Vars &x, const Vars &y, const Vars &u) {
    return {x[1] * y[0] + u[0], sin(x[0]) - x[1]};
}

Vars aux_constraint(const Vars &x, const Vars &y, const Vars &u) {
    return {y[0] * y[0] + x[0] - 0.5 * u[0]};
}

void aux_algebraic(oracle::Random &rnd) {
    const NonlinDASys sys(aux_dynamics, aux_constraint, 2, 1, 1);
    test::check(sys.dim() == 2 && sys.input_dim() == 1 && sys.constraint_dim() == 1,
                "nonlinDASys: the sizes");
    // the states of the trees are x and the algebraic y
    const Tensor x = rnd.point(2), y = rnd.point(1), u = rnd.point(1);
    const Vars xs = aux_vars(0, 2), ys = aux_vars(2, 1), us = aux_vars(3, 1);
    const lean::Reply reply = aux_build("nonlinDASys.build", 3, 1, aux_dynamics(xs, ys, us),
                                        aux_constraint(xs, ys, us), Tensor::concat({x, y}, 0), u);
    aux_same_values("nonlinDASys: f", sys.dynamics(x, y, u), reply, "y");
    aux_same_values("nonlinDASys: g", sys.constraints(x, y, u), reply, "z");
}

Vars aux_parametric(const Vars &x, const Vars &u, const Vars &p) {
    return {p[0] * x[1] + u[0], sin(x[0]) - p[1] * x[1]};
}

void aux_param(oracle::Random &rnd) {
    const NonlinParamSys sys(aux_parametric, 2, 1, 2);
    test::check(sys.dim() == 2 && sys.input_dim() == 1 && sys.param_dim() == 2,
                "nonlinParamSys: the sizes");
    // the parameters are further inputs of the trees
    const Tensor x = rnd.point(2), u = rnd.point(1), p = rnd.point(2);
    const Vars xs = aux_vars(0, 2), us = aux_vars(2, 1), ps = aux_vars(3, 2);
    const lean::Reply reply = aux_build("nonlinParamSys.build", 2, 3, aux_parametric(xs, us, ps),
                                        {}, x, Tensor::concat({u, p}, 0));
    aux_same_values("nonlinParamSys: f", sys.at(p).dynamics(x, u), reply, "y");
}

void aux_reset(oracle::Random &rnd) {
    const NonlinearReset reset(aux_field, 2, 1, 2);
    test::check(reset.pre_state_dim() == 2 && reset.input_dim() == 1 && reset.post_state_dim() == 2,
                "nonlinearReset: the sizes");
    const Tensor x = rnd.point(2), u = rnd.point(1);
    const Vars xs = aux_vars(0, 2), us = aux_vars(2, 1);
    const lean::Reply reply = aux_build("nonlinearReset.build", 2, 1, aux_field(xs, us), {}, x, u);
    aux_same_values("nonlinearReset: f", reset.evaluate(x, u), reply, "y");
}

/// The level set of two constraints: the values of its functions at a point, the dimension and the
/// comparisons.
void aux_level_set(oracle::Random &rnd) {
    // two constraints, an inequality and an equality
    const Vars x = aux_vars(0, 2);
    const Vars f = {x[0] * x[0] + x[1] - 1.0, sin(x[1]) - x[0]};
    const LevelSet L(f, 2, {CompOp::le, CompOp::eq});
    test::check(L.dim() == 2 && L.equations().size() == 2, "levelSet: the sizes");
    const Tensor at = rnd.point(2);
    Json ops = Json::array();
    for (const CompOp op : L.comp_ops()) {
        ops.push(Json(int(op)));
    }
    // the build from the trees of the constraints and their comparisons
    const lean::Reply reply =
        lean::ask("levelSet.build", {{"n", L.dim()},
                                     {"m", 0},
                                     {"f", lean::Wire(aux_trees(f, 2), oracle::dtype())},
                                     {"x", lean::Tensor(at.expand_dims(-1))},
                                     {"u", lean::Tensor(Tensor::zeros({0, 1}))},
                                     {"ops", lean::Wire(ops, "")}});
    test::check(reply.get<int64_t>("n") == 2, "levelSet: the dimension");
    test::check(reply.get<std::vector<int64_t>>("ops") == std::vector<int64_t>{0, 2},
                "levelSet: the comparisons");
    const std::vector<double> p = at.data();
    aux_same_values("levelSet: f", Tensor({L.equations()[0].eval(p), L.equations()[1].eval(p)}),
                    reply, "y");
}

/// The closed loop of a plant and a network: the plant at a point, the sampling period and the
/// network's layers at the point's state.
void aux_neur_net(oracle::Random &rnd) {
    const NonlinearSys plant(aux_field, 2, 1);
    const Tensor W = rnd.matrix(1, 2), b = rnd.point(1);
    const nn::NeuralNetwork net{nn::detail::Pairs{}, {{W, b}}, {nn::Activation::tanh}};
    const NeurNetContrSys sys(plant, net, 0.1);
    const Tensor x = rnd.point(2), u = rnd.point(1);
    const Vars xs = aux_vars(0, 2), us = aux_vars(2, 1);
    const lean::Reply reply =
        lean::ask("neurNetContrSys.build",
                  {{"n", 2},
                   {"m", 1},
                   {"f", lean::Wire(aux_trees(aux_field(xs, us), 2), oracle::dtype())},
                   {"x", lean::Tensor(x.expand_dims(-1))},
                   {"u", lean::Tensor(u.expand_dims(-1))},
                   {"dt", sys.dt()}});
    test::check(reply.get<int64_t>("n") == sys.plant().dim() &&
                    reply.get<int64_t>("m") == sys.plant().input_dim(),
                "neurNetContrSys: the sizes");
    test::check(reply.get<double>("dt") == 0.1, "neurNetContrSys: the sampling period");
    aux_same_values("neurNetContrSys: f", sys.plant().dynamics(x, u), reply, "y");
    // the network: its image of the point by both
    const Zonotope X(x, x.zeros_like({0, 2}));
    // a point has no generators of its own: the centers of the images
    const lean::Zonotope Y = lean::evaluate_network(
        {lean::NnLayer::linear(W, b), lean::NnLayer::tanh()}, lean::Zonotope(X));
    test::check(sys.network().evaluate(X).center().data() == Y.center().gather().data(),
                "neurNetContrSys: the network");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nonlinearReset.build")) {
        return test::finish("lean constructor functions");
    }
    oracle::run("nonlinearSysDT.build", aux_discrete);
    oracle::run("nonlinearARX.build", aux_arx);
    oracle::run("nonlinDASys.build", aux_algebraic);
    oracle::run("nonlinParamSys.build", aux_param);
    oracle::run("nonlinearReset.build", aux_reset);
    oracle::run("levelSet.build", aux_level_set);
    oracle::run("neurNetContrSys.build", aux_neur_net);
    return test::finish("lean constructor functions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
