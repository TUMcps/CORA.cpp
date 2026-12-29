// test_lean_constructor_systems - the constructors of systems, transitions and partitions
//
// Against CORALean's structures.
//
// Each request holds the raw fields, the reply the object CORALean builds of them and one proven
// operation (`<class>.build`): CORA.cpp's object of the same raw fields holds the same numbers,
// field by field, and the operation on it gives the same. A certificate of the kind
// `constructor`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/contDynamics.m [constructor]
// ORACLE: contDynamics/@linearSys/linearSys.m [constructor]
// ORACLE: contDynamics/@linearSysDT/linearSysDT.m [constructor]
// ORACLE: contDynamics/@linearARX/linearARX.m [constructor]
// ORACLE: hybridDynamics/@linearReset/linearReset.m [constructor]
// ORACLE: hybridDynamics/@transition/transition.m [constructor]
// ORACLE: discrDynamics/@partition/partition.m [constructor]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
namespace oracle = test::oracle;
using oracle::fields;
using oracle::same;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The stored matrices of a system against the object of the reply.
template <class Sys>
void aux_same_terms(const std::string &what, const Sys &sys, const lean::Reply &built) {
    same(what + ": A", sys.A(), built, "A");
    same(what + ": B", *sys.B(), built, "B");
    same(what + ": c", *sys.c(), built, "c");
    same(what + ": C", *sys.C(), built, "C");
    same(what + ": D", *sys.D(), built, "D");
    same(what + ": k", *sys.k(), built, "k");
    same(what + ": E", *sys.E(), built, "E");
    same(what + ": F", *sys.F(), built, "F");
}

void aux_linear_sys(oracle::Random &rnd) {
    const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2), c = rnd.point(3), C = rnd.matrix(2, 3),
                 D = rnd.matrix(2, 2), k = rnd.point(2), E = rnd.matrix(3, 2), F = rnd.matrix(2, 3);
    const LinearSys sys(A, B, c, C, D, k, E, F);
    const Zonotope U = rnd.zonotope(2, 4), W = rnd.zonotope(2, 3), V = rnd.zonotope(3, 2);
    const Tensor u = rnd.point(2), v = rnd.point(3);
    const lean::Reply reply = lean::ask(
        // the raw fields; the columns of the offsets as matrices
        "linearSys.build", {{"A", lean::Tensor(A)},
                            {"B", lean::Tensor(B)},
                            {"c", lean::Tensor(c.expand_dims(-1))},
                            {"C", lean::Tensor(C)},
                            {"D", lean::Tensor(D)},
                            {"k", lean::Tensor(k.expand_dims(-1))},
                            {"E", lean::Tensor(E)},
                            {"F", lean::Tensor(F)},
                            {"U", lean::Zonotope(U)},
                            {"uVec", lean::Tensor(u.expand_dims(-1))},
                            {"W", lean::Zonotope(W)},
                            {"V", lean::Zonotope(V)},
                            {"vVec", lean::Tensor(v.expand_dims(-1))}});
    // the stored matrices, then the canonical form of the object
    aux_same_terms("linearSys", sys, reply.member("built"));
    const CanonicalForm cf = sys.canonical_form(U, u.expand_dims(-1), W, V, v.expand_dims(-1));
    oracle::check(cf.U, reply.get<lean::Zonotope>("U"));
    oracle::check(cf.u, reply.get<lean::Interval>("u"));
}

void aux_linear_sys_dt(oracle::Random &rnd) {
    const int steps = 3, order = 20;
    const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2), c = rnd.point(3), C = rnd.matrix(2, 3),
                 D = rnd.matrix(2, 2), k = rnd.point(2), E = rnd.matrix(3, 2), F = rnd.matrix(2, 3);
    const double dt = 0.1;
    const LinearSysDT sys(A, B, c, C, D, k, E, F, dt);
    ReachProblem<> problem;
    problem.initial_set = rnd.zonotope(3, 6);
    problem.t_final = dt * steps;
    // without sets of inputs and disturbances the input of every step is the offset
    const std::vector<lean::Zonotope> inputs(steps, Zonotope(c, c.zeros_like({0, 3})));
    const lean::Reply reply =
        lean::ask("linearSysDT.build", {{"A", lean::Tensor(A)},
                                        {"B", lean::Tensor(B)},
                                        {"c", lean::Tensor(c.expand_dims(-1))},
                                        {"C", lean::Tensor(C)},
                                        {"D", lean::Tensor(D)},
                                        {"k", lean::Tensor(k.expand_dims(-1))},
                                        {"E", lean::Tensor(E)},
                                        {"F", lean::Tensor(F)},
                                        oracle::number("dt", dt),
                                        {"X0", lean::Zonotope(*problem.initial_set)},
                                        {"U", inputs},
                                        {"order", order}});
    // the stored fields, then the reach sets of the object
    aux_same_terms("linearSysDT", sys, reply);
    same("linearSysDT: dt", sys.time_step(), reply, "dt");
    const ReachSet<> R = sys.reach(problem, alg::DiscreteStandard{.zonotope_order = order});
    const auto theirs = reply.get<std::vector<lean::Zonotope>>("R");
    test::check(R.time_point.size() == theirs.size(), "linearSysDT: steps");
    for (std::size_t i = 0; i < theirs.size() && i < R.time_point.size(); ++i) {
        oracle::check("linearSysDT: reach", R.time_point[i], theirs[i]);
    }
}

void aux_linear_arx(oracle::Random &rnd) {
    const int64_t q = 2, m = 1, p = 2, K = 4;
    const double dt = 0.1;
    std::vector<Tensor> A, B;
    Json As = Json::array(), Bs = Json::array();
    // the matrices of every lag
    for (int64_t i = 0; i <= p; ++i) {
        if (i < p) {
            A.push_back(rnd.matrix(q, q) * 0.4);
            As.push(wire(A.back()));
        }
        B.push_back(rnd.matrix(q, m));
        Bs.push(wire(B.back()));
    }
    const LinearARX sys(Tensor::stack(A), Tensor::stack(B), dt);
    ReachProblem<> problem;
    problem.initial_set = Zonotope(rnd.point(p * q), rnd.matrix(p * q + 1, p * q) * 0.25);
    problem.input_set = Zonotope(rnd.point(m), rnd.matrix(2, m) * 0.25);
    problem.t_final = double(K - 1) * dt;
    // no nominal input
    const lean::Tensor u(Tensor::zeros({K, m}));
    const lean::Reply reply =
        lean::ask("linearARX.build", {{"A", lean::Wire(As, oracle::dtype())},
                                      {"B", lean::Wire(Bs, oracle::dtype())},
                                      oracle::number("dt", dt),
                                      {"Y0", lean::Zonotope(*problem.initial_set)},
                                      {"U", lean::Zonotope(*problem.input_set)},
                                      {"u", u},
                                      {"K", K}});
    // the matrices that CORALean stores
    const auto As_built = reply.get<std::vector<lean::Tensor>>("A");
    const auto Bs_built = reply.get<std::vector<lean::Tensor>>("B");
    test::check(int64_t(As_built.size()) == p && int64_t(Bs_built.size()) == p + 1,
                "linearARX: as many matrices");
    for (int64_t i = 0; i <= p; ++i) {
        if (i < p && i < int64_t(As_built.size())) {
            oracle::check(sys.A_bar().slice(0, i, i + 1).squeeze(0), As_built[std::size_t(i)]);
        }
        if (i < int64_t(Bs_built.size())) {
            oracle::check(sys.B_bar().slice(0, i, i + 1).squeeze(0), Bs_built[std::size_t(i)]);
        }
    }
    // the time step, then the reach sets of the object
    same("linearARX: dt", sys.time_step(), reply, "dt");
    const ReachSet<> R = sys.reach(problem);
    const auto theirs = reply.get<std::vector<lean::Zonotope>>("Y");
    test::check(R.time_point.size() == theirs.size(), "linearARX: steps");
    for (std::size_t i = 0; i < theirs.size() && i < R.time_point.size(); ++i) {
        oracle::check("linearARX: reach", R.time_point[i], theirs[i]);
    }
}

/// The object of the raw fields and one operation on it.
void aux_transition(oracle::Random &rnd) {
    const int64_t n = 3, target = 2;
    const Tensor W = rnd.matrix(n, n), w = rnd.point(n), A = rnd.matrix(4, n),
                 b = rnd.matrix(4, 1).squeeze(-1);
    const Zonotope Rg = rnd.zonotope(n, 5);
    const Transition T(Polytope(A, b), LinearReset(W, std::nullopt, w), target);
    const lean::Reply reply =
        lean::ask("transition.build", {fields("guard", {{"A", wire(A)}, {"b", wire(b)}}),
                                       {"W", lean::Tensor(W)},
                                       {"w", lean::Tensor(w.expand_dims(-1))},
                                       {"target", target},
                                       {"Rg", lean::Zonotope(Rg)}});
    const Polytope guard = std::get<Polytope>(T.guard());
    same("transition: guard A", guard.A(), reply.member("guard"), "A");
    same("transition: guard b", guard.b(), reply.member("guard"), "b");
    const LinearReset &reset = std::get<LinearReset>(T.reset());
    same("transition: W", reset.A(), reply, "W");
    same("transition: w", *reset.c(), reply, "w");
    test::check(T.target() == reply.get<int64_t>("target"), "transition: target");
    // the float jump appends the generators of its rounding errors, zero at nearest
    const Zonotope after = reset.evaluate(Rg).as<Zonotope>();
    const lean::Zonotope jump = reply.get<lean::Zonotope>("Z");
    const Tensor G = jump.generators().gather();
    oracle::check(after.center().expand_dims(-1), jump.center().gather());
    oracle::check(after.generators().matrix_transpose(), G.slice(-1, 0, after.nr_generators()));
    test::check(G.slice(-1, after.nr_generators(), G.shape()[1]).abs().max().item() == 0,
                "transition: no further generator");
}

void aux_partition(oracle::Random &rnd) {
    std::vector<std::vector<double>> dividers;
    std::vector<lean::Tensor> raw;
    for (const int64_t count : {3, 2}) {
        std::vector<double> d{rnd.uniform(-2, -1)};
        for (int64_t i = 0; i < count; ++i) {
            d.push_back(d.back() + rnd.uniform(0.1, 1.0));
        }
        raw.emplace_back(Tensor::from_data(d, {count + 1, 1}));
        dividers.push_back(d);
    }
    // the object against CORALean's
    const Partition C(dividers);
    const lean::Reply reply = lean::ask("partition.build", {{"dividers", raw}});
    const auto built = reply.get<std::vector<lean::Tensor>>("dividers");
    test::check(built.size() == C.dividers().size(), "partition: as many dimensions");
    for (std::size_t i = 0; i < built.size() && i < C.dividers().size(); ++i) {
        const std::vector<double> &d = C.dividers()[i];
        oracle::check(Tensor::from_data(d, {int64_t(d.size()), 1}), built[i]);
    }
    const std::vector<Interval> boxes = C.cell_intervals();
    const std::vector<lean::Reply> theirs = reply.list("Is");
    test::check(boxes.size() == theirs.size(), "partition: as many cells");
    for (std::size_t i = 0; i < boxes.size() && i < theirs.size(); ++i) {
        same("partition: inf", boxes[i].inf(), theirs[i], "inf");
        same("partition: sup", boxes[i].sup(), theirs[i], "sup");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return test::finish("lean constructor systems");
    }
    oracle::run("linearSys.build", aux_linear_sys);
    oracle::run("linearSysDT.build", aux_linear_sys_dt);
    oracle::run("linearARX.build", aux_linear_arx);
    oracle::run("transition.build", aux_transition);
    oracle::run("partition.build", aux_partition);
    return test::finish("lean constructor systems");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
