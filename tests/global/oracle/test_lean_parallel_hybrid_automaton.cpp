// test_lean_parallel_hybrid_automaton - resets, transitions and parallel automata against CORALean
//
// The reset algebra of #622 is the oracle's in CORA.cpp's order: linearReset.lift (eye is the lift
// of the empty reset), synchronize, resolve and nonlinearReset; nonlinearReset.lift, synchronize
// and resolve tree for tree, and NonlinearReset::evaluate at points global.expr's values. A
// transition's lift and synchronize are polytope.lift and polytope.and of the guards with the
// reset ops. Of a parallel automaton, merge_flows (linear), merge_transition_sets and
// location_product are parallelHybridAutomaton.mergeFlows and mergeTransitionSets with the
// invariants lifted and intersected by the polytope ops, for every location tuple of two
// components that bind each other's outputs and a global input. The reach of a parallel
// automaton is the oracle's hybridAutomaton.reach of its location products, and the set after an
// instant jump is transition.jump of the set before it. NonlinearReset::evaluate of a set
// (NonlinearSysDT::output_set) is not compared.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@linearReset/eye.m
// ORACLE: hybridDynamics/@linearReset/lift.m
// ORACLE: hybridDynamics/@linearReset/nonlinearReset.m
// ORACLE: hybridDynamics/@linearReset/resolve.m
// ORACLE: hybridDynamics/@linearReset/synchronize.m
// ORACLE: hybridDynamics/@location/instantReset.m
// ORACLE: hybridDynamics/@nonlinearReset/lift.m
// ORACLE: hybridDynamics/@nonlinearReset/resolve.m
// ORACLE: hybridDynamics/@nonlinearReset/synchronize.m
// ORACLE: hybridDynamics/@parallelHybridAutomaton/locationProduct.m
// ORACLE: hybridDynamics/@parallelHybridAutomaton/mergeFlows.m
// ORACLE: hybridDynamics/@parallelHybridAutomaton/mergeInvariants.m
// ORACLE: hybridDynamics/@parallelHybridAutomaton/mergeTransitionSets.m
// ORACLE: hybridDynamics/@parallelHybridAutomaton/reach.m
// ORACLE: hybridDynamics/@transition/lift.m
// ORACLE: hybridDynamics/@transition/synchronize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/hybrid_automaton.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::expr::Program;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The wire matrix of a tensor (a vector is a column).
Json aux_wire(const Tensor &T) { return lean::Tensor::from(T).to_json(); }

/// The oracle's matrix of a reply.
lean::Tensor aux_read(const Json &j) { return lean::Tensor::from_json(lean::dtype(), j); }

/// A request of `op` at the current dtype.
Json aux_request(const std::string &op) {
    Json r = Json::object();
    r.set("op", op).set("dtype", lean::dtype());
    return r;
}

/// A list of integers.
Json aux_ints(const std::vector<int64_t> &v) {
    Json out = Json::array();
    for (const int64_t k : v) {
        out.push(k);
    }
    return out;
}

/// A reset on the wire: A, B and c if it has them.
Json aux_reset(const LinearReset &r, Json out = Json::object()) {
    out.set("A", aux_wire(r.A()));
    if (r.B()) {
        out.set("B", aux_wire(*r.B()));
    }
    if (r.c()) {
        out.set("c", aux_wire(*r.c()));
    }
    return out;
}

/// The binds of every component: [c, i], c = -1 a global input.
Json aux_binds(const std::vector<std::vector<InputBind>> &binds) {
    Json out = Json::array();
    for (const auto &comp : binds) {
        Json slots = Json::array();
        for (const InputBind &b : comp) {
            slots.push(Json::array().push(b.component).push(b.index));
        }
        out.push(slots);
    }
    return out;
}

/// Whether every value of a reply's matrix is zero.
bool aux_zero(const Json &j) {
    for (const double v : aux_read(j).gather().data()) {
        if (v != 0) {
            return false;
        }
    }
    return true;
}

/// CORA.cpp's reset against the oracle's A, B and c: a missing B or c is a zero one.
void aux_check_reset(const std::string &what, const LinearReset &r, const Json &reply) {
    test::oracle::check(what + ".A", r.A(), aux_read(reply.at("A")));
    const Json *B = reply.find("B"), *c = reply.find("c");
    const bool has_B = r.B() && r.B()->numel() > 0;
    if (has_B && B) {
        test::oracle::check(what + ".B", *r.B(), aux_read(*B));
    } else {
        test::check(!has_B && (!B || aux_zero(*B)), what + ": B as the oracle's");
    }
    if (r.c() && c) {
        test::oracle::check(what + ".c", *r.c(), aux_read(*c));
    } else {
        test::check((!r.c() || r.c()->abs().sum().item() == 0) && (!c || aux_zero(*c)),
                    what + ": c as the oracle's");
    }
}

/// CORA.cpp's expressions against the oracle's trees.
void aux_check_trees(const std::string &what, const std::vector<tensor::Expr> &f,
                     const Json &reply) {
    test::check(reply.at("raised").is_null(), what + ": the oracle raises not");
    const Json &trees = reply.at("f");
    test::check(trees.size() == f.size(), what + ": as many expressions as the oracle");
    for (std::size_t k = 0; k < f.size() && k < trees.size(); ++k) {
        test::check(test::expr::tree(f[k]) == trees[k].text,
                    what + "[" + std::to_string(k) + "]: the oracle's tree " + trees[k].text);
    }
}

/// The step indices of the expressions of a program.
std::vector<tensor::Expr> aux_exprs(const Program &p, const std::vector<int> &ids) {
    std::vector<tensor::Expr> out;
    out.reserve(ids.size());
    for (const int k : ids) {
        out.push_back(p.at(k));
    }
    return out;
}

/// The step indices on the wire.
Json aux_steps(const std::vector<int> &ids) {
    Json out = Json::array();
    for (const int k : ids) {
        out.push(k);
    }
    return out;
}

/// The halfspace polytope of k random rows on n states.
Polytope aux_polytope(test::oracle::Random &rnd, int64_t k, int64_t n) {
    return {rnd.matrix(k, n), rnd.point(k).abs() + 1.0};
}


// Resets ------------------------------------------------------------------------------------------

/// linearReset.lift, of a reset with and without inputs, with and without the identity; eye.
void aux_linear_lift(test::oracle::Random &rnd) {
    for (const bool identity : {true, false}) {
        for (const bool inputs : {true, false}) {
            const LinearReset r(rnd.matrix(2, 2),
                                inputs ? std::optional<Tensor>(rnd.matrix(2, 2)) : std::nullopt,
                                rnd.point(2));
            const std::vector<int64_t> sb{3, 1},
                ib = inputs ? std::vector<int64_t>{2, 0} : std::vector<int64_t>{};
            Json req = aux_reset(r, aux_request("linearReset.lift"));
            req.set("N", 4)
                .set("M", 3)
                .set("stateBind", aux_ints(sb))
                .set("inputBind", aux_ints(ib));
            req.set("identity", identity);
            aux_check_reset("linearReset.lift", r.lift(4, 3, sb, ib, identity), lean::call(req));
        }
    }
    // eye: the lift of the empty reset with the identity
    Json req = aux_request("linearReset.lift");
    req.set("A", aux_wire(Tensor::zeros({0, 0})))
        .set("N", 3)
        .set("M", 2)
        .set("stateBind", Json::array())
        .set("inputBind", Json::array())
        .set("identity", true);
    aux_check_reset("linearReset.eye", LinearReset::eye(3, 2), lean::call(req));
}

/// linearReset.synchronize of three resets, one without c.
void aux_linear_synchronize(test::oracle::Random &rnd) {
    const std::vector<LinearReset> resets{
        LinearReset(rnd.matrix(3, 3), rnd.matrix(3, 2), rnd.point(3)),
        LinearReset(rnd.matrix(3, 3), rnd.matrix(3, 2)),
        LinearReset(rnd.matrix(3, 3), rnd.matrix(3, 2), rnd.point(3))};
    for (const std::vector<int64_t> &ids : {std::vector<int64_t>{}, {0, 2}}) {
        Json list = Json::array();
        for (const LinearReset &r : resets) {
            list.push(aux_reset(r));
        }
        Json req = aux_request("linearReset.synchronize");
        req.set("resets", list).set("idStates", aux_ints(ids));
        aux_check_reset("linearReset.synchronize", LinearReset::synchronize(resets, ids),
                        lean::call(req));
    }
}

/// linearReset.resolve: inputs bound to global inputs and to outputs of two components.
void aux_linear_resolve(test::oracle::Random &rnd) {
    const std::vector<Tensor> outputs{rnd.matrix(2, 4), rnd.matrix(1, 4)};
    const std::vector<std::vector<std::vector<InputBind>>> cases{
        {{{-1, 1}, {1, 0}}, {{0, 1}, {-1, 0}}},
        {{{0, 0}}, {{1, 0}, {0, 1}, {-1, 2}}},
        {{{0, 0}, {1, 0}}, {}}};
    for (const auto &binds : cases) {
        int64_t slots = 0;
        for (const auto &comp : binds) {
            slots += int64_t(comp.size());
        }
        const LinearReset r(rnd.matrix(4, 4), rnd.matrix(4, slots), rnd.point(4));
        Json outs = Json::array();
        for (const Tensor &C : outputs) {
            outs.push(aux_wire(C));
        }
        Json req = aux_reset(r, aux_request("linearReset.resolve"));
        req.set("outputs", outs).set("inputBinds", aux_binds(binds));
        aux_check_reset("linearReset.resolve", r.resolve(outputs, binds), lean::call(req));
    }
}

/// linearReset.nonlinearReset: the expressions A x + B u + c, a zero weight skipped.
void aux_linear_nonlinear(test::oracle::Random &rnd) {
    Tensor A = rnd.matrix(2, 3);
    A = A.multiply(Tensor::from_data({1, 0, 1, 1, 1, 0}, {2, 3}));
    const LinearReset r(A, rnd.matrix(2, 1), rnd.point(2));
    Json req = aux_reset(r, aux_request("linearReset.nonlinearReset"));
    aux_check_trees("linearReset.nonlinearReset", r.nonlinear_reset().expressions(),
                    lean::call(req));
}

/// nonlinearReset.lift, synchronize and resolve tree for tree; evaluate at points.
void aux_nonlinear(test::oracle::Random &rnd) {
    // f(x, u) = (x0 u0 + x1, x1 - 2.5 x0) on two states and one input
    Program p;
    const int x0 = p.var(0), x1 = p.var(1), u0 = p.var(2);
    const int f0 = p.plus(p.times(x0, u0), x1), f1 = p.minus(x1, p.times(p.c(2.5), x0));
    const NonlinearReset r(aux_exprs(p, {f0, f1}), 2, 1);
    for (const bool identity : {true, false}) {
        Json req = aux_request("nonlinearReset.lift");
        req.set("program", p.steps).set("f", aux_steps({f0, f1})).set("N", 4).set("M", 2);
        req.set("stateBind", aux_ints({2, 0})).set("inputBind", aux_ints({1}));
        req.set("identity", identity);
        aux_check_trees("nonlinearReset.lift", r.lift(4, 2, {2, 0}, {1}, identity).expressions(),
                        lean::call(req));
    }
    // two resets of three states and one input, the identity on state 1
    Program q;
    const int y0 = q.var(0), y1 = q.var(1), y2 = q.var(2), v = q.var(3);
    const std::vector<int> a{q.times(y0, y1), q.c(0.0), q.plus(y2, v)},
        b{q.c(1.5), q.minus(y1, y0), q.times(v, v)};
    const std::vector<NonlinearReset> two{NonlinearReset(aux_exprs(q, a), 3, 1),
                                          NonlinearReset(aux_exprs(q, b), 3, 1)};
    Json req = aux_request("nonlinearReset.synchronize");
    req.set("program", q.steps)
        .set("resets", Json::array().push(aux_steps(a)).push(aux_steps(b)))
        .set("q", 3)
        .set("idStates", aux_ints({1}));
    aux_check_trees("nonlinearReset.synchronize",
                    NonlinearReset::synchronize(two, {1}).expressions(), lean::call(req));
    // resolve: three slots, a global input and the outputs of two components on three states
    Program s;
    const int z0 = s.var(0), z1 = s.var(1), z2 = s.var(2), s0 = s.var(3), s1 = s.var(4),
              s2 = s.var(5);
    const std::vector<int> f{s.plus(s.times(z0, s0), s1), s.minus(z1, s2), s.times(z2, s1)};
    const std::vector<int> y0s{s.times(s.c(0.5), z2)}, y1s{s.plus(z0, z1), s.times(z1, z1)};
    const std::vector<std::vector<InputBind>> binds{{{1, 1}, {-1, 0}}, {{0, 0}}};
    Json reqr = aux_request("nonlinearReset.resolve");
    reqr.set("program", s.steps)
        .set("f", aux_steps(f))
        .set("n", 3)
        .set("outputs", Json::array().push(aux_steps(y0s)).push(aux_steps(y1s)))
        .set("inputBinds", aux_binds(binds));
    const NonlinearReset full(aux_exprs(s, f), 3, 3);
    aux_check_trees("nonlinearReset.resolve",
                    full.resolve({aux_exprs(s, y0s), aux_exprs(s, y1s)}, binds).expressions(),
                    lean::call(reqr));
    // evaluate at points: the values of global.expr at (x, u)
    for (int k = 0; k < 4; ++k) {
        const Tensor x = rnd.point(2), u = rnd.point(1);
        Json pt = lean::wire_scalars({x.data()[0], x.data()[1], u.data()[0]});
        Json reqe = aux_request("global.expr");
        reqe.set("program", p.steps).set("points", Json::array().push(pt));
        const Json reply = lean::call(reqe);
        const std::vector<double> mine = r.evaluate(x, u).data();
        const std::vector<double> theirs{
            lean::read_scalars(reply.at("values")[std::size_t(f0)].at("v"))[0],
            lean::read_scalars(reply.at("values")[std::size_t(f1)].at("v"))[0]};
        test::oracle::check("nonlinearReset.evaluate", Tensor::from_data(mine, {2}),
                            Tensor::from_data(theirs, {2}));
    }
}


// Transitions -------------------------------------------------------------------------------------

/// Transition::lift and synchronize: the guards by the polytope ops, the resets by the reset ops.
void aux_transitions(test::oracle::Random &rnd) {
    const Polytope g1 = aux_polytope(rnd, 2, 2), g2 = aux_polytope(rnd, 3, 2);
    const LinearReset r1(rnd.matrix(2, 2), rnd.matrix(2, 1), rnd.point(2)),
        r2(rnd.matrix(2, 2), std::nullopt, rnd.point(2));
    const Transition t1(g1, r1, 1, "go"), t2(g2, r2, 0, "go");
    const std::vector<int64_t> sb1{0, 2}, sb2{3, 1};
    // the lifts: the guard by polytope.lift, the reset by linearReset.lift
    const Transition l1 = t1.lift(4, 2, sb1, {1}, false), l2 = t2.lift(4, 2, sb2, {}, false);
    for (const auto &[t, l, sb, ib] :
         {std::tuple{&t1, &l1, sb1, std::vector<int64_t>{1}}, {&t2, &l2, sb2, {}}}) {
        test::oracle::check("transition.lift.guard", std::get<Polytope>(l->guard()),
                            lean::Polytope(std::get<Polytope>(t->guard())).lift(4, sb));
        Json req = aux_reset(std::get<LinearReset>(t->reset()), aux_request("linearReset.lift"));
        req.set("N", 4).set("M", 2).set("stateBind", aux_ints(sb)).set("inputBind", aux_ints(ib));
        req.set("identity", false);
        aux_check_reset("transition.lift.reset", std::get<LinearReset>(l->reset()),
                        lean::call(req));
        test::check(l->target() == t->target() && l->label() == t->label(),
                    "transition.lift: the target and the label stay");
    }
    // the joint jump: the guards by polytope.and, the resets by linearReset.synchronize
    const Transition s = Transition::synchronize({l1, l2}, {}, 3);
    test::oracle::check("transition.synchronize.guard", std::get<Polytope>(s.guard()),
                        lean::Polytope(std::get<Polytope>(l1.guard()))
                            .intersect(lean::Polytope(std::get<Polytope>(l2.guard()))));
    Json req = aux_request("linearReset.synchronize");
    req.set("resets", Json::array()
                          .push(aux_reset(std::get<LinearReset>(l1.reset())))
                          .push(aux_reset(std::get<LinearReset>(l2.reset()))))
        .set("idStates", Json::array());
    aux_check_reset("transition.synchronize.reset", std::get<LinearReset>(s.reset()),
                    lean::call(req));
    test::check(s.target() == 3 && s.label() == "go", "transition.synchronize: target and label");
}


// Parallel automata -------------------------------------------------------------------------------

/// Two components of two states and two locations each: component 0 reads output 0 of component
/// 1, component 1 the global input 0 and output 0 of component 0 (its own output C0). Labels:
/// "sync" in both (twice in a location of component 1), "a" and "b" in one each, unlabeled ones.
ParallelHybridAutomaton aux_pha(test::oracle::Random &rnd) {
    const Tensor C0 = rnd.matrix(1, 2);
    const auto reset = [&](int64_t m) {
        return LinearReset(rnd.matrix(2, 2) * 0.5,
                           m > 0 ? std::optional<Tensor>(rnd.matrix(2, m)) : std::nullopt,
                           rnd.point(2));
    };
    const auto loc0 = [&](std::vector<Transition> t) {
        return Location("l", aux_polytope(rnd, 2, 2), std::move(t),
                        LinearSys(rnd.matrix(2, 2), rnd.matrix(2, 1), C0), rnd.point(2));
    };
    const auto loc1 = [&](std::vector<Transition> t) {
        return Location("l", aux_polytope(rnd, 2, 2), std::move(t),
                        LinearSys(rnd.matrix(2, 2), rnd.matrix(2, 2)), rnd.point(2));
    };
    // component 0: an unlabeled jump and "sync", then "sync" and "b"
    const HybridAutomaton H0("H0",
                             {loc0({Transition(aux_polytope(rnd, 1, 2), reset(1), 1),
                                    Transition(aux_polytope(rnd, 2, 2), reset(0), 1, "sync")}),
                              loc0({Transition(aux_polytope(rnd, 1, 2), reset(1), 0, "sync"),
                                    Transition(aux_polytope(rnd, 1, 2), reset(0), 0, "b")})});
    // component 1: "sync" twice and "a", then an unlabeled jump
    const HybridAutomaton H1("H1", {loc1({Transition(aux_polytope(rnd, 1, 2), reset(2), 1, "sync"),
                                          Transition(aux_polytope(rnd, 2, 2), reset(0), 0, "sync"),
                                          Transition(aux_polytope(rnd, 1, 2), reset(0), 1, "a")}),
                                    loc1({Transition(aux_polytope(rnd, 1, 2), reset(2), 0)})});
    return {"pha", {H0, H1}, {{InputBind{1, 0}}, {InputBind{-1, 0}, InputBind{0, 0}}}};
}

/// The components in their locations on the wire.
Json aux_components(const ParallelHybridAutomaton &P, const std::vector<int64_t> &tuple) {
    Json comps = Json::array();
    for (std::size_t i = 0; i < P.components().size(); ++i) {
        const HybridAutomaton &H = P.components()[i];
        const Location &loc = H.locations()[std::size_t(tuple[i])];
        const auto &sys = std::get<LinearSys>(loc.flow());
        Json labels = Json::array(), transitions = Json::array();
        // the labels of every location, the transitions of this one
        for (const Location &l : H.locations()) {
            for (const Transition &t : l.transitions()) {
                labels.push(t.label());
            }
        }
        for (const Transition &t : loc.transitions()) {
            Json tj = aux_reset(std::get<LinearReset>(t.reset()));
            tj.set("guard", lean::Polytope(std::get<Polytope>(t.guard())).to_json())
                .set("target", t.target())
                .set("label", t.label());
            transitions.push(tj);
        }
        // the component: its binds, its output, its flow and where it is
        Json c = Json::object();
        c.set("stateBind", aux_ints(P.state_binds()[i]))
            .set("inputBinds", aux_binds({P.input_binds()[i]})[0])
            .set("A", aux_wire(sys.A()))
            .set("c", aux_wire(loc.c()))
            .set("locations", int64_t(H.locations().size()))
            .set("location", tuple[i])
            .set("labels", labels)
            .set("transitions", transitions);
        if (sys.B()) {
            c.set("B", aux_wire(*sys.B()));
        }
        if (sys.C()) {
            c.set("C", aux_wire(*sys.C()));
        }
        comps.push(c);
    }
    return comps;
}

/// The oracle's invariant of a tuple: the lifted invariants intersected.
lean::Polytope aux_invariant(const ParallelHybridAutomaton &P, const std::vector<int64_t> &tuple) {
    std::optional<lean::Polytope> out;
    for (std::size_t i = 0; i < P.components().size(); ++i) {
        const Location &loc = P.components()[i].locations()[std::size_t(tuple[i])];
        const lean::Polytope lifted =
            lean::Polytope(std::get<Polytope>(loc.invariant())).lift(P.dim(), P.state_binds()[i]);
        out = out ? out->intersect(lifted) : lifted;
    }
    return *out;
}

/// merge_flows, merge_invariants, merge_transition_sets and location_product of every tuple.
void aux_merges(test::oracle::Random &rnd) {
    const ParallelHybridAutomaton P = aux_pha(rnd);
    int64_t joint = 0;
    for (int64_t k = 0; k < P.number_of_locations(); ++k) {
        const std::vector<int64_t> tuple = P.location_tuple(k);
        const Json comps = aux_components(P, tuple);
        // the flow
        Json req = aux_request("parallelHybridAutomaton.mergeFlows");
        req.set("N", P.dim()).set("components", comps);
        const Json flow = lean::call(req);
        const MergedFlow mf = P.merge_flows(tuple);
        const auto &sys = std::get<LinearSys>(mf.flow);
        aux_check_reset("mergeFlows", LinearReset(sys.A(), sys.B(), mf.c), flow);
        // the invariant
        const lean::Polytope inv = aux_invariant(P, tuple);
        test::oracle::check("mergeInvariants", std::get<Polytope>(P.merge_invariants(tuple)), inv);
        // the transitions
        Json reqt = aux_request("parallelHybridAutomaton.mergeTransitionSets");
        reqt.set("N", P.dim()).set("components", comps);
        const Json theirs = lean::call(reqt).at("transitions");
        const std::vector<Transition> mine = P.merge_transition_sets(tuple);
        test::check(mine.size() == theirs.size(), "mergeTransitionSets: as many as the oracle");
        for (std::size_t t = 0; t < mine.size() && t < theirs.size(); ++t) {
            const std::string what = "mergeTransitionSets[" + std::to_string(t) + "]";
            test::oracle::check(what + ".guard", std::get<Polytope>(mine[t].guard()),
                                lean::Polytope::from_json(lean::dtype(), theirs[t].at("guard")));
            aux_check_reset(what, std::get<LinearReset>(mine[t].reset()), theirs[t]);
            test::check(mine[t].target() == theirs[t].at("target").integer(),
                        what + ": the oracle's target");
        }
        joint += int64_t(mine.size());
        // the product: the same flow, invariant and transitions
        const Location L = P.location_product(tuple);
        aux_check_reset("locationProduct.flow",
                        LinearReset(std::get<LinearSys>(L.flow()).A(), L.B(), L.c()), flow);
        test::oracle::check("locationProduct.invariant", std::get<Polytope>(L.invariant()), inv);
        test::check(L.transitions().size() == theirs.size(),
                    "locationProduct: the oracle's transitions");
        for (std::size_t t = 0; t < L.transitions().size() && t < theirs.size(); ++t) {
            aux_check_reset("locationProduct.transition",
                            std::get<LinearReset>(L.transitions()[t].reset()), theirs[t]);
        }
    }
    test::check(joint >= 6, "mergeTransitionSets: unlabeled and labeled joint transitions");
}

/// The thermostat pair of 1-D components: component 1 reads component 0's state.
ParallelHybridAutomaton aux_thermostats() {
    const auto m1 = [](double v) { return Tensor::from_data({v}, {1, 1}); };
    const auto half = [&](double a, double b) {
        return Polytope(m1(a), Tensor::from_data({b}, {1}));
    };
    const auto plane = [&](double b) {
        return Polytope(Tensor::zeros({0, 1}), Tensor::zeros({0}), m1(1),
                        Tensor::from_data({b}, {1}));
    };
    // a contraction for every jump; A heats towards 4, B on its input
    const LinearReset id(m1(0.875), std::nullopt, Tensor::from_data({0.125}, {1}));
    const HybridAutomaton A(
        "A", {Location("on", half(1, 2), {Transition(plane(2), id, 1)},
                       LinearSys(m1(-0.5), Tensor::zeros({1, 1})), Tensor::from_data({2.0}, {1})),
              Location("off", half(-1, -1), {Transition(plane(1), id, 0)},
                       LinearSys(m1(-0.5), Tensor::zeros({1, 1})), Tensor::from_data({0.0}, {1}))});
    // B's flows read A's state
    const HybridAutomaton B(
        "B", {Location("on", half(1, 3), {Transition(plane(3), id, 1)},
                       LinearSys(m1(-0.25), m1(0.5)), Tensor::from_data({1.0}, {1})),
              Location("off", half(-1, -1.5), {Transition(plane(1.5), id, 0)},
                       LinearSys(m1(-0.5), m1(0.25)), Tensor::from_data({0.0}, {1}))});
    return {"thermostats", {A, B}, {{InputBind{1, 0}}, {InputBind{0, 0}}}};
}

/// The reach of the thermostats: the oracle's hybridAutomaton.reach of the location products.
void aux_reach() {
    const ParallelHybridAutomaton P = aux_thermostats();
    // the flat automaton of every location product
    std::vector<Location> products;
    products.reserve(std::size_t(P.number_of_locations()));
    for (int64_t k = 0; k < P.number_of_locations(); ++k) {
        products.push_back(P.location_product(P.location_tuple(k)));
    }
    const HybridAutomaton flat("flat", products);
    // a start in both "on", the verified float steps
    const Zonotope R0(Tensor::from_data({1.5, 2.0}, {2}),
                      Tensor::from_data({0.0625, 0.0, 0.0, 0.0625}, {2, 2}));
    alg::HybridStandard alg{.time_step = {0.0625},
                            .flow = {alg::Standard{.taylor_terms = 6, .zonotope_order = 8}}};
    alg::Standard standard = *alg.flow.front().get<alg::Standard>();
    standard.linear_step = alg::LinearStep::coralean;
    alg.flow = {standard};
    alg.check_flow_certified = true;
    alg.time_point_swap = false;
    // the branches, their locations and every set bit for bit
    const HybridReachSet mine =
        P.reach({.initial_set = R0, .start_locations = {0, 0}, .t_final = 2.0}, alg);
    const std::vector<lean::HybridBranch> theirs = lean::HybridAutomaton::reach(
        flat, {.initial_set = R0, .start_location = 0, .t_final = 2.0}, alg);
    test::check(mine.branches.size() == theirs.size() && theirs.size() >= 2,
                "parallelHybridAutomaton.reach: the oracle's branches");
    for (std::size_t b = 0; b < theirs.size() && b < mine.branches.size(); ++b) {
        const ReachSet<Set> &m = mine.branches[b];
        const std::string name = "reach branch " + std::to_string(b);
        test::check(m.location == theirs[b].location && m.parent == theirs[b].parent.value_or(-1),
                    name + ": the oracle's location and parent");
        test::check(m.time_interval.size() == theirs[b].time_interval.size(),
                    name + ": the oracle's number of sets");
        for (std::size_t k = 0; k < m.time_interval.size() && k < theirs[b].time_interval.size();
             ++k) {
            const auto &Z = m.time_interval[k].as<Zonotope>();
            test::oracle::check(name + ".c", Z.center().expand_dims(-1),
                                theirs[b].time_interval[k].center().expand_dims(-1));
            test::oracle::check(name + ".G", Z.generators().matrix_transpose(),
                                theirs[b].time_interval[k].generators().matrix_transpose());
        }
    }
}

/// An instant jump: the set of the next branch is transition.jump of the instant branch's set.
void aux_instant(test::oracle::Random &rnd) {
    const Tensor W = rnd.matrix(2, 2), w = rnd.point(2);
    const Polytope box(Interval(Tensor::from_data({-4, -4}, {2}), Tensor::from_data({4, 4}, {2})));
    const HybridAutomaton H(
        "H",
        {Location("jump", box, {Transition(Polytope::inf(2), LinearReset(W, std::nullopt, w), 1)},
                  LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})),
                  Tensor::from_data({0.0, 0.0}, {2})),
         Location("stay", Polytope::inf(2), {},
                  LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})),
                  Tensor::from_data({0.0, 0.0}, {2}))});
    const Zonotope X(rnd.point(2), rnd.matrix(3, 2));
    // the verified float steps, which the lean backend computes
    alg::Standard standard;
    standard.linear_step = alg::LinearStep::coralean;
    alg::HybridStandard alg{.time_step = {0.25}, .flow = {standard}};
    alg.guard_intersect = alg::ZonoGirard{};
    const HybridReachSet R = H.reach({.initial_set = X, .t_final = 0.5}, alg);
    test::check(R.branches.size() >= 2 && R.branches[0].algorithm == "instant",
                "instantReset: an instant branch, then the reset set");
    const Zonotope &before = R.branches[0].time_point.front().as<Zonotope>();
    const Zonotope &after = R.branches[1].time_point.front().as<Zonotope>();
    const lean::Zonotope jump = lean::Transition::jump(W, w.expand_dims(-1), before);
    const Tensor jg = jump.generators().gather();
    test::oracle::check("instantReset.c", after.center().expand_dims(-1), jump.center().gather());
    test::oracle::check("instantReset.G", after.generators().matrix_transpose(),
                        jg.slice(-1, 0, after.nr_generators()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearReset.lift", aux_linear_lift);
    test::oracle::run("linearReset.synchronize", aux_linear_synchronize);
    test::oracle::run("linearReset.resolve", aux_linear_resolve);
    test::oracle::run("linearReset.nonlinearReset", aux_linear_nonlinear);
    test::oracle::run("nonlinearReset.lift", aux_nonlinear);
    test::oracle::run("transition.jump", aux_transitions);
    test::oracle::run("parallelHybridAutomaton.mergeFlows", aux_merges);
    test::oracle::run("hybridAutomaton.reach", [](test::oracle::Random &) { aux_reach(); });
    test::oracle::run("transition.jump", aux_instant);
    return test::finish("lean parallel_hybrid_automaton");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
