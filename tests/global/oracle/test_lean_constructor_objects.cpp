// test_lean_constructor_objects - the constructors of locations, automata, two linear systems
//
// Against CORALean's structures: each request holds the raw fields, the reply the object CORALean
// builds of them and one proven evaluation of it (`<class>.build`): CORA.cpp's object of the same
// raw fields holds the same numbers, field by field, and the evaluation of it gives the same. A
// certificate of the kind `constructor`.
// A parallel automaton: the state blocks that its constructor gives the components are
// parallelHybridAutomaton.build (ParallelHybridAutomaton.stateBinds, which partition the joint
// state), for one to five components of one to three states; the name, the components and the
// input binds are those given.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/location.m [constructor]
// ORACLE: hybridDynamics/@hybridAutomaton/hybridAutomaton.m [constructor]
// ORACLE: hybridDynamics/@parallelHybridAutomaton/parallelHybridAutomaton.m [constructor]
// ORACLE: contDynamics/@linParamSys/linParamSys.m [constructor]
// ORACLE: contDynamics/@linProbSys/linProbSys.m [constructor]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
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
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::same;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set as CORA.cpp's reset maps it, against the oracle's float jump, whose further generators
/// (of its rounding errors) are zero at nearest.
void aux_same_jump(const std::string &what, const Zonotope &mine, const lean::Zonotope &theirs) {
    const Tensor G = theirs.generators().gather();
    oracle::check(mine.center().expand_dims(-1), theirs.center().gather());
    oracle::check(mine.generators().matrix_transpose(), G.slice(-1, 0, mine.nr_generators()));
    test::check(G.slice(-1, mine.nr_generators(), G.shape()[1]).abs().sum().item() == 0,
                what + ": no further generator");
}

/// The raw fields of one location and CORA.cpp's location of them.
std::pair<Json, Location> aux_location(oracle::Random &rnd, const std::string &name) {
    const int64_t n = 2;
    const Tensor A = rnd.matrix(n, n), c = rnd.point(n);
    const Tensor H = rnd.matrix(3, n), h = rnd.point(3);
    Json transitions = Json::array();
    std::vector<Transition> mine;
    for (const int64_t target : {2, 0}) {
        const Tensor G = rnd.matrix(2, n), g = rnd.point(2), W = rnd.matrix(n, n), w = rnd.point(n);
        mine.emplace_back(Polytope(G, g), LinearReset(W, std::nullopt, w), target);
        transitions.push(Json::object()
                             .set("guard", Json::object().set("A", wire(G)).set("b", wire(g)))
                             .set("W", wire(W))
                             .set("w", wire(w))
                             .set("target", target));
    }
    Json raw = Json::object()
                   .set("flow", Json::object().set("A", wire(A)).set("c", wire(c)))
                   .set("invariant", Json::object().set("A", wire(H)).set("b", wire(h)))
                   .set("transitions", transitions);
    return {raw, Location(name, Polytope(H, h), mine, LinearSys(A, std::nullopt, c, std::nullopt))};
}

/// Every field of the location against the object of the reply, and its flow and resets at X.
void aux_same_location(const Location &loc, const lean::Reply &reply, const Zonotope &X) {
    const LinearSys &flow = std::get<LinearSys>(loc.flow());
    same("location: A", flow.A(), reply, "A");
    same("location: c", *flow.c(), reply, "c");
    const Polytope invariant = std::get<Polytope>(loc.invariant());
    same("location: invariant A", invariant.A(), reply.member("invariant"), "A");
    same("location: invariant b", invariant.b(), reply.member("invariant"), "b");
    aux_same_jump("location: flow",
                  LinearReset(flow.A(), std::nullopt, flow.c()).evaluate(X).as<Zonotope>(),
                  reply.get<lean::Zonotope>("flow"));
    const std::vector<lean::Reply> theirs = reply.list("transitions");
    test::check(theirs.size() == loc.transitions().size(), "location: as many transitions");
    // one transition after the other, in the order given
    for (std::size_t i = 0; i < theirs.size() && i < loc.transitions().size(); ++i) {
        const Transition &T = loc.transitions()[i];
        const Polytope guard = std::get<Polytope>(T.guard());
        same("location: guard A", guard.A(), theirs[i].member("guard"), "A");
        same("location: guard b", guard.b(), theirs[i].member("guard"), "b");
        const LinearReset &reset = std::get<LinearReset>(T.reset());
        same("location: W", reset.A(), theirs[i], "W");
        same("location: w", *reset.c(), theirs[i], "w");
        test::check(T.target() == theirs[i].get<int64_t>("target"), "location: target");
        aux_same_jump("location: jump", reset.evaluate(X).as<Zonotope>(),
                      theirs[i].get<lean::Zonotope>("Z"));
    }
}

/// An operand of raw fields.
lean::Operand aux_raw(const char *key, const Json &value) {
    return {key, lean::Wire(value, oracle::dtype())};
}

void aux_hybrid(oracle::Random &rnd) {
    const Zonotope X = rnd.zonotope(2, 3);
    const auto [raw, loc] = aux_location(rnd, "one");
    aux_same_location(
        loc,
        lean::ask("location.build", {aux_raw("location", raw), {"X", lean::Zonotope(X)}})
            .member("location"),
        X);
    // three locations, their transitions between them
    Json list = Json::array();
    std::vector<Location> locations;
    for (const char *name : {"a", "b", "c"}) {
        auto [fields, location] = aux_location(rnd, name);
        list.push(fields);
        locations.push_back(std::move(location));
    }
    // the automaton of the same locations, location by location
    const HybridAutomaton HA("automaton", locations);
    const std::vector<lean::Reply> theirs =
        lean::ask("hybridAutomaton.build", {aux_raw("locations", list), {"X", lean::Zonotope(X)}})
            .list("locations");
    test::check(theirs.size() == HA.locations().size(), "hybridAutomaton: as many locations");
    for (std::size_t i = 0; i < theirs.size() && i < HA.locations().size(); ++i) {
        aux_same_location(HA.locations()[i], theirs[i], X);
    }
}


// Parallel automata -------------------------------------------------------------------------------

/// Whether two tensors hold the same numbers in the same shape.
bool aux_equal(const Tensor &a, const Tensor &b) {
    return a.shape() == b.shape() && a.data() == b.data();
}

/// A component of n states and one location with one input.
HybridAutomaton aux_block(oracle::Random &rnd, const std::string &name, int64_t n) {
    return {name,
            {Location("l", Polytope(rnd.matrix(2, n), rnd.point(2)), {},
                      LinearSys(rnd.matrix(n, n), rnd.matrix(n, 1)), rnd.point(n))}};
}

/// Whole numbers on the wire.
Json aux_ints(const std::vector<int64_t> &v) {
    Json out = Json::array();
    for (const int64_t k : v) {
        out.push(k);
    }
    return out;
}

/// The component i that the automaton keeps is the one given.
void aux_same_component(const HybridAutomaton &mine, const HybridAutomaton &given,
                        const std::string &what) {
    const Location &a = mine.locations()[0];
    const Location &b = given.locations()[0];
    const auto &A = std::get<LinearSys>(a.flow()), &B = std::get<LinearSys>(b.flow());
    const auto &G = std::get<Polytope>(a.invariant()), &H = std::get<Polytope>(b.invariant());
    test::check(mine.name() == given.name() && aux_equal(A.A(), B.A()) &&
                    aux_equal(*A.B(), *B.B()) && aux_equal(G.A(), H.A()) &&
                    aux_equal(G.b(), H.b()) && aux_equal(a.c(), b.c()),
                what);
}

/// The state blocks against the oracle's; the components and the binds are those given.
void aux_parallel(oracle::Random &rnd) {
    for (int64_t count = 1; count <= 5; ++count) {
        std::vector<HybridAutomaton> components;
        std::vector<std::vector<InputBind>> binds;
        std::vector<int64_t> dims;
        for (int64_t i = 0; i < count; ++i) {
            const auto n = 1 + static_cast<int64_t>(rnd.uniform(0.0, 2.999));
            dims.push_back(n);
            components.push_back(aux_block(rnd, "H" + std::to_string(i), n));
            binds.push_back({InputBind{-1, i}});
        }
        // the automaton of the components
        const ParallelHybridAutomaton P("blocks", components, binds);
        // the oracle's blocks of the same dimensions
        const Json blocks =
            lean::ask("parallelHybridAutomaton.build", {aux_raw("dims", aux_ints(dims))})
                .get<Json>("stateBinds");
        Json mine = Json::array();
        for (const std::vector<int64_t> &block : P.state_binds()) {
            mine.push(aux_ints(block));
        }
        test::check(mine == blocks, "parallelHybridAutomaton: the blocks " + blocks.dump());
        // what is kept as given
        test::check(P.name() == "blocks" && P.components().size() == components.size() &&
                        P.input_binds().size() == binds.size(),
                    "parallelHybridAutomaton: the name, as many components and binds");
        for (std::size_t i = 0; i < components.size() && i < P.components().size(); ++i) {
            const InputBind &b = P.input_binds()[i][0];
            test::check(b.component == -1 && b.index == int64_t(i),
                        "parallelHybridAutomaton: the binds");
            aux_same_component(P.components()[i], components[i],
                               "parallelHybridAutomaton: component " + std::to_string(i));
        }
    }
}

void aux_param(oracle::Random &rnd) {
    const int64_t n = 3;
    const Tensor C = rnd.matrix(n, n), B = rnd.matrix(n, 2), c = rnd.point(n);
    std::vector<Tensor> generators;
    Json list = Json::array();
    for (int i = 0; i < 2; ++i) {
        generators.push_back(rnd.matrix(n, n));
        list.push(wire(generators.back()));
    }
    // CORA.cpp's system and the oracle's of the same fields
    const LinParamSys sys(Zonotope::matrix(C, Tensor::stack(generators)), B, c);
    const lean::Reply reply = lean::ask(
        "linParamSys.build", {aux_raw("mZ", Json::object().set("c", wire(C)).set("G", list)),
                              {"B", lean::Tensor(B)},
                              {"c", lean::Tensor(c.expand_dims(-1))}});
    // the matrix zonotope field by field, then its interval matrix
    same("linParamSys: center", sys.A().center(), reply.member("mZ"), "c");
    const auto theirs = reply.member("mZ").get<std::vector<lean::Tensor>>("G");
    test::check(theirs.size() == generators.size(), "linParamSys: as many generators");
    for (std::size_t i = 0; i < theirs.size() && i < generators.size(); ++i) {
        oracle::check(sys.A().generators().slice(0, int64_t(i), int64_t(i) + 1).squeeze(0),
                      theirs[i]);
    }
    same("linParamSys: B", *sys.B(), reply, "B");
    same("linParamSys: c", sys.c(), reply, "c");
    const Interval I = sys.A().interval();
    same("linParamSys: inf", I.inf(), reply.member("IM"), "inf");
    same("linParamSys: sup", I.sup(), reply.member("IM"), "sup");
}

void aux_prob(oracle::Random &rnd) {
    const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2), C = rnd.matrix(3, 2);
    const LinProbSys sys(A, B, C);
    const Zonotope X = rnd.zonotope(3, 4);
    const lean::Reply reply = lean::ask("linProbSys.build", {{"A", lean::Tensor(A)},
                                                             {"B", lean::Tensor(B)},
                                                             {"C", lean::Tensor(C)},
                                                             {"X", lean::Zonotope(X)}});
    // the three matrices, then the image of X
    same("linProbSys: A", sys.A(), reply, "A");
    same("linProbSys: B", sys.B().value(), reply, "B");
    same("linProbSys: C", sys.C(), reply, "C");
    aux_same_jump("linProbSys: A X", X.linear_map(sys.A()), reply.get<lean::Zonotope>("Z"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("location.build")) {
        return test::finish("lean constructor objects");
    }
    oracle::run("location.build", aux_hybrid);
    oracle::run("linParamSys.build", aux_param);
    oracle::run("linProbSys.build", aux_prob);
    oracle::run("parallelHybridAutomaton.build", aux_parallel);
    return test::finish("lean constructor objects");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
