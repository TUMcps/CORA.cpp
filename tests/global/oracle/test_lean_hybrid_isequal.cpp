// test_lean_hybrid_isequal - isequal, == and != of transitions, locations and hybrid automata
//
// For affine resets, linear flows and halfspace regions the verdict is that of CORALean's
// StoredTransition.isequalFloat and StoredLocation.isequalFloat: equal is a proof that every number
// agrees up to the tolerance and that each region lies in the other one enlarged by it
// (StoredLocation.isequalFloat_within and its siblings; isequalFloat_exact at tolerance 0).
//
// See also: Transition::isequal, Location::isequal, verdict_testing.h

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@transition/isequal.m [one-sided]
// ORACLE: hybridDynamics/@transition/eq.m [one-sided]
// ORACLE: hybridDynamics/@transition/ne.m [one-sided]
// ORACLE: hybridDynamics/@location/isequal.m [one-sided]
// ORACLE: hybridDynamics/@location/eq.m [one-sided]
// ORACLE: hybridDynamics/@location/ne.m [one-sided]
// ORACLE: hybridDynamics/@hybridAutomaton/isequal.m [one-sided]
// ORACLE: hybridDynamics/@hybridAutomaton/eq.m [one-sided]
// ORACLE: hybridDynamics/@hybridAutomaton/ne.m [one-sided]
// ORACLE: hybridDynamics/@parallelHybridAutomaton/isequal.m [one-sided]
// ORACLE: hybridDynamics/@parallelHybridAutomaton/eq.m [one-sided]
// ORACLE: hybridDynamics/@parallelHybridAutomaton/ne.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::sets::Polytope;
namespace oracle = test::oracle;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The wire ----------------------------------------------------------------------------------------

/// The stored matrix under `name`; nothing where the object has none.
void aux_set(Json &out, const char *name, const std::optional<Tensor> &x) {
    if (x) {
        out.set(name, wire(*x));
    }
}

/// The guard, the reset, the target and the label.
Json aux_json(const Transition &t) {
    const auto &reset = std::get<LinearReset>(t.reset());
    Json r = Json::object().set("A", wire(reset.A()));
    aux_set(r, "B", reset.B());
    aux_set(r, "c", reset.c());
    return Json::object()
        .set("guard", oracle::rows_of(std::get<Polytope>(t.guard())))
        .set("reset", r)
        .set("target", Json::array().push(Json(t.target())))
        .set("label", Json(t.label()));
}

/// The invariant, the flow and the transitions.
Json aux_json(const Location &loc) {
    const auto &flow = std::get<LinearSys>(loc.flow());
    Json f = Json::object().set("A", wire(flow.A()));
    aux_set(f, "B", flow.B());
    aux_set(f, "c", flow.c());
    aux_set(f, "C", flow.C());
    aux_set(f, "D", flow.D());
    aux_set(f, "k", flow.k());
    aux_set(f, "E", flow.E());
    aux_set(f, "F", flow.F());
    Json transitions = Json::array();
    for (const Transition &t : loc.transitions()) {
        transitions.push(aux_json(t));
    }
    return Json::object()
        .set("invariant", oracle::rows_of(std::get<Polytope>(loc.invariant())))
        .set("flow", f)
        .set("c", wire(loc.c()))
        .set("transitions", transitions);
}

/// The locations in their order.
Json aux_json(const HybridAutomaton &HA) {
    Json out = Json::array();
    for (const Location &loc : HA.locations()) {
        out.push(aux_json(loc));
    }
    return out;
}

Json aux_json(const ParallelHybridAutomaton &parallel) {
    Json out = Json::array();
    for (const HybridAutomaton &HA : parallel.components()) {
        out.push(aux_json(HA));
    }
    return out;
}

/// The bindings, a global input as the component 0.
Json aux_binds(const ParallelHybridAutomaton &parallel) {
    Json out = Json::array();
    for (const std::vector<InputBind> &component : parallel.input_binds()) {
        Json pairs = Json::array();
        for (const InputBind &bind : component) {
            pairs.push(Json::array().push(Json(bind.component + 1)).push(Json(bind.index)));
        }
        out.push(pairs);
    }
    return out;
}


// The comparison ----------------------------------------------------------------------------------

/// How many verdicts were true and false, over all cases.
int count_true = 0, count_false = 0;

/// The oracle's verdict on two transitions, locations or automata.
template <class T>
bool aux_theirs(const std::string &op, const T &a, const T &b, double tol) {
    return oracle::verdict(op, {{"x", aux_json(a)}, {"y", aux_json(b)}}, tol);
}

bool aux_theirs(const std::string &op, const ParallelHybridAutomaton &a,
                const ParallelHybridAutomaton &b, double tol) {
    return oracle::verdict(op,
                           {{"x", aux_json(a)},
                            {"y", aux_json(b)},
                            {"bindsX", aux_binds(a)},
                            {"bindsY", aux_binds(b)}},
                           tol);
}

/// isequal at three tolerances, == and != at the default one.
template <class T>
void aux_compare(const std::string &cls, const T &a, const T &b) {
    // the proof on the backend pass too, where it is off by default
    const LinProgCheckScope checked("on");
    const double default_tol = resolve_tol(std::nullopt);
    for (const double tol : {0.0, default_tol, 1e-6}) {
        const bool theirs = aux_theirs(cls + ".isequal", a, b, tol);
        test::check(a.isequal(b, tol) == theirs, cls + ": isequal at " + std::to_string(tol));
        (theirs ? count_true : count_false) += 1;
        if (tol == default_tol) {
            test::check((a == b) == theirs && (a != b) == !theirs, cls + ": == and !=");
        }
    }
}


// The objects -------------------------------------------------------------------------------------

/// The matrices of an automaton: a plane that bounces off a wall. `scale` multiplies the rows of
/// the regions, `by` moves an entry of the flow, of the reset or of the guard.
struct Parts {
    Tensor A, B, J, a;
    double scale = 1.0, flow = 0.0, reset = 0.0, guard = 0.0;
};

Transition aux_transition(const Parts &p, int64_t target, const std::string &label = "") {
    const Tensor row = p.a * p.scale, b = Tensor::ones({1}) * (p.scale * (1.0 + p.guard));
    return {Polytope(row, b), LinearReset(p.J * (1.0 + p.reset), p.B), target, label};
}

Location aux_location(const Parts &p, std::vector<Transition> transitions) {
    const Polytope inside(p.a * -p.scale, Tensor::ones({1}) * p.scale);
    return {"l", inside, std::move(transitions),
            LinearSys(p.A * (1.0 + p.flow), p.B, Tensor::ones({2}), std::nullopt)};
}

HybridAutomaton aux_automaton(const Parts &p) {
    return {"a",
            {aux_location(p, {aux_transition(p, 0), aux_transition(p, 1, "go")}),
             aux_location(p, {aux_transition(p, 0, "back")})}};
}

/// Two copies, the inputs of the second read the outputs of the first or global inputs.
ParallelHybridAutomaton aux_parallel(const Parts &p, bool global) {
    const HybridAutomaton HA = aux_automaton(p);
    const std::vector<InputBind> first{{-1, 0}}, second{{global ? -1 : 0, 0}};
    return {"p", {HA, HA}, {first, second}};
}


// The cases ---------------------------------------------------------------------------------------

/// The parts against themselves, against scaled rows and against each part moved.
std::vector<Parts> aux_variants(const Parts &p) {
    std::vector<Parts> out{p};
    Parts scaled = p;
    scaled.scale = 4.0;
    out.push_back(scaled);
    for (const double by : {1e-15, 1e-9, 1e-2}) {
        for (double Parts::*part : {&Parts::flow, &Parts::reset, &Parts::guard}) {
            Parts moved = p;
            moved.*part = by;
            out.push_back(moved);
        }
    }
    return out;
}

Parts aux_random(oracle::Random &rnd) {
    return {rnd.matrix(2, 2), rnd.matrix(2, 1), rnd.matrix(2, 2), rnd.matrix(1, 2)};
}

void aux_transitions(oracle::Random &rnd) {
    const Parts p = aux_random(rnd);
    for (const Parts &q : aux_variants(p)) {
        aux_compare("transition", aux_transition(p, 0), aux_transition(q, 0));
    }
    // the target and the label count
    aux_compare("transition", aux_transition(p, 0), aux_transition(p, 1));
    aux_compare("transition", aux_transition(p, 0), aux_transition(p, 0, "go"));
    // an absent offset is zero, another number of inputs is another reset
    const Polytope guard(p.a, Tensor::ones({1}));
    const Transition none(guard, LinearReset(p.J), 0, "");
    aux_compare("transition", none,
                Transition(guard, LinearReset(p.J, std::nullopt, Tensor::zeros({2})), 0, ""));
    aux_compare("transition", none, aux_transition(p, 0));
}

void aux_locations(oracle::Random &rnd) {
    const Parts p = aux_random(rnd);
    const Transition s = aux_transition(p, 0), t = aux_transition(p, 1, "go");
    for (const Parts &q : aux_variants(p)) {
        aux_compare("location", aux_location(p, {s, t}),
                    aux_location(q, {aux_transition(q, 1, "go"), aux_transition(q, 0)}));
    }
    // every transition once, whatever the order
    aux_compare("location", aux_location(p, {s, s, t}), aux_location(p, {s, t, t}));
    aux_compare("location", aux_location(p, {s, s, t}), aux_location(p, {s, t, s}));
    aux_compare("location", aux_location(p, {s, t}), aux_location(p, {s}));
    // the output matrix counts
    const Polytope all(p.a, Tensor::ones({1}));
    aux_compare("location", Location("l", all, {s}, LinearSys(p.A, p.B)),
                Location("l", all, {s}, LinearSys(p.A, p.B, std::nullopt, p.a)));
}

void aux_automata(oracle::Random &rnd) {
    const Parts p = aux_random(rnd);
    for (const Parts &q : aux_variants(p)) {
        aux_compare("hybridAutomaton", aux_automaton(p), aux_automaton(q));
    }
    // the order and the number of the locations count
    const Location a = aux_location(p, {}), b = aux_location(p, {aux_transition(p, 0)});
    aux_compare("hybridAutomaton", HybridAutomaton("x", {a, b}), HybridAutomaton("y", {b, a}));
    aux_compare("hybridAutomaton", HybridAutomaton("x", {b, a}), HybridAutomaton("y", {b}));
}

void aux_parallels(oracle::Random &rnd) {
    const Parts p = aux_random(rnd);
    for (const Parts &q : aux_variants(p)) {
        aux_compare("parallelHybridAutomaton", aux_parallel(p, false), aux_parallel(q, false));
    }
    aux_compare("parallelHybridAutomaton", aux_parallel(p, false), aux_parallel(p, true));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("transition.isequal")) {
        return test::finish("lean hybrid isequal");
    }
    oracle::run("transition.isequal", aux_transitions);
    oracle::run("location.isequal", aux_locations);
    oracle::run("hybridAutomaton.isequal", aux_automata);
    oracle::run("parallelHybridAutomaton.isequal", aux_parallels);
    test::check(count_true > 20 && count_false > 20, "both verdicts occur");
    return test::finish("lean hybrid isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
