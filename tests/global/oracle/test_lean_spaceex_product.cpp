// test_lean_spaceex_product - the product of two automata against CORALean's
//
// priv_product against global.spaceexProduct (SpaceEx.productMode_runs: the location of a pair has
// the derivatives, the invariant and the steps of both), location by location: the flows, the
// invariants and the jumps with their targets, labels, guards and resets, bit for bit.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: converter/spaceex2cora/phase1/step4/automatonProduct.m
// ORACLE: converter/spaceex2cora/phase1/step4/ProductMerge.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "dynamics/spaceex/private/priv.h"
#include "global/oracle/expr_program.h"
#include "global/oracle/oracle_testing.h"
#include "spaceex_oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora::dynamics;
using cora::Json;
using test::spaceex::Expr;
using test::spaceex::Program;
namespace oracle = test::oracle;
namespace spaceex = test::spaceex;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A condition f <= 0 or f == 0 and the relation that the oracle makes it from.
Condition aux_condition(const Expr &f, bool equality) { return {f, equality, false, -1, {}}; }

/// The assignments for the oracle.
Json aux_assignments(Program &p, const std::vector<Assignment> &list) {
    Json out = Json::array();
    for (const Assignment &a : list) {
        const int value = spaceex::step(p, a.value);
        out.push(Json::object().set("var", a.variable).set("value", value));
    }
    return out;
}

/// The conditions for the oracle: f <= 0 and f == 0 as relations with 0.
Json aux_conditions(Program &p, const std::vector<Condition> &list) {
    Json out = Json::array();
    for (const Condition &c : list) {
        const int f = spaceex::step(p, c.f), zero = p.c(0.0);
        out.push(
            Json::object().set("cmp", c.equality ? "eq" : "le").set("lhs", f).set("rhs", zero));
    }
    return out;
}

/// The locations of an automaton for the oracle.
Json aux_modes(Program &p, const Instance &a) {
    Json out = Json::array();
    for (const Mode &mode : a.modes) {
        Json jumps = Json::array();
        for (const Jump &j : mode.jumps) {
            jumps.push(Json::object()
                           .set("target", j.target)
                           .set("label", j.label)
                           .set("guard", aux_conditions(p, j.guard))
                           .set("reset", aux_assignments(p, j.reset)));
        }
        out.push(Json::object()
                     .set("flow", aux_assignments(p, mode.flow))
                     .set("invariant", aux_conditions(p, mode.invariant))
                     .set("jumps", jumps));
    }
    return out;
}

/// Whether the assignments are the oracle's.
bool aux_same(const std::vector<Assignment> &mine, const Json &theirs) {
    bool same = mine.size() == theirs.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        same = mine[i].variable == theirs[i].at("var").integer() &&
               test::expr::tree(mine[i].value) == theirs[i].at("value").text;
    }
    return same;
}

/// Whether the conditions are the oracle's.
bool aux_same(const std::vector<Condition> &mine, const Json &theirs) {
    bool same = mine.size() == theirs.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        same = mine[i].equality == theirs[i].at("equality").boolean &&
               test::expr::tree(mine[i].f) == theirs[i].at("f").text;
    }
    return same;
}

/// An automaton of random locations over its variable and a shared one, with random jumps.
Instance aux_automaton(oracle::Random &rnd, int variable, int shared, const std::string &own) {
    const auto below = [&](int n) { return int(rnd.uniform(0.0, double(n) - 1e-9)); };
    const Expr x = Expr::var(variable), s = Expr::var(shared);
    const int locations = 1 + below(3);
    Instance out{own, {own}, {{}}, {variable, shared}, {}, {}, true};
    for (int l = 0; l < locations; ++l) {
        Mode mode{"l" + std::to_string(l),
                  {l},
                  {{variable, x * Expr(rnd.uniform(0.1, 1.0)), {}}},
                  {},
                  {},
                  {}};
        // both give the shared variable the same derivative, bracketed in two ways
        mode.flow.push_back({shared, variable == 0 ? s * (s * s) : (s * s) * s, {}});
        mode.invariant.push_back(aux_condition(x - Expr(rnd.uniform(1.0, 2.0)), false));
        const int jumps = below(4);
        for (int k = 0; k < jumps; ++k) {
            const int which = below(4);
            const std::string label = which == 0   ? ""
                                      : which == 1 ? "go"
                                      : which == 2 ? "end"
                                                   : own;
            Jump jump{below(locations),
                      label,
                      {aux_condition(x + s, k % 2 == 0)},
                      {{variable, -x + Expr(double(k)), {}}},
                      {}};
            if (below(2) == 0) {
                jump.reset.push_back({shared, s + Expr(1.0), {}});
            }
            // the location with its jumps
            mode.jumps.push_back(jump);
        }
        out.modes.push_back(mode);
    }
    return out;
}

/// The product of two random automata.
void aux_product(oracle::Random &rnd) {
    const Instance a = aux_automaton(rnd, 0, 2, "a"), b = aux_automaton(rnd, 1, 2, "b");
    const Instance mine = priv_product({a, b});
    Program p;
    const Json first = aux_modes(p, a), second = aux_modes(p, b);
    Json request = spaceex::request("global.spaceexProduct", p);
    request.set("a", first).set("b", second);
    const Json reply = cora::lean::call(request);
    const Json &modes = reply.at("modes");
    // location by location, jump by jump
    test::check(modes.size() == mine.modes.size(), "a location per pair");
    for (std::size_t l = 0; l < mine.modes.size() && l < modes.size(); ++l) {
        const Mode &mode = mine.modes[l];
        const Json &theirs = modes[l];
        const std::string name = "location " + std::to_string(l);
        test::check(aux_same(mode.flow, theirs.at("flow")), name + ": flow");
        test::check(aux_same(mode.invariant, theirs.at("invariant")), name + ": invariant");
        const Json &jumps = theirs.at("jumps");
        test::check(jumps.size() == mode.jumps.size(), name + ": the jumps");
        for (std::size_t j = 0; j < mode.jumps.size() && j < jumps.size(); ++j) {
            const Jump &jump = mode.jumps[j];
            test::check(jump.target == jumps[j].at("target").integer() &&
                            jump.label == jumps[j].at("label").text &&
                            aux_same(jump.guard, jumps[j].at("guard")) &&
                            aux_same(jump.reset, jumps[j].at("reset")),
                        name + ": jump " + std::to_string(j));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.spaceexProduct", [](oracle::Random &rnd) {
        for (int i = 0; i < 40; ++i) {
            aux_product(rnd);
        }
    });
    return test::finish("lean spaceex product");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
