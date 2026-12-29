// test_lean_spaceex_sets - the sets of conditions against CORALean's
//
// priv_region turns the conditions of relations into a polytope
// (global.spaceexRegion: SpaceEx.polytopeFloat_mem, at the reals a point meets the conditions iff
// it lies in the polytope) or a level set (SpaceEx.levelSetFloat_mem), priv_apply_config the entry
// initially of a cfg file into an interval (global.spaceexInitial: SpaceEx.initialSetFloat_mem)
// and the entry forbidden into unsafe sets of those regions.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: converter/spaceex2cora/phase1/step5/eq2set.m [reals]
// ORACLE: converter/spaceex2cora/phase3/auxiliary/parseInitial.m [reals]
// ORACLE: converter/spaceex2cora/phase3/auxiliary/parseForbidden.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/spaceex/private/priv.h"
#include "global/oracle/expr_program.h"
#include "global/oracle/oracle_testing.h"
#include "global/private/priv_xml.h"
#include "spaceex_oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

using namespace cora::dynamics;
using cora::Json;
using cora::sets::CompOp;
using cora::sets::LevelSet;
using cora::sets::Polytope;
using test::spaceex::Expr;
using test::spaceex::Program;
namespace oracle = test::oracle;
namespace spaceex = test::spaceex;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's region of the relations over the states `vars` of `variables` variables.
Json aux_oracle_region(const Conjunction &relations, const std::vector<int> &vars, int variables) {
    Program p;
    const Json wire = spaceex::relations(p, relations);
    Json request = spaceex::request("global.spaceexRegion", p);
    request.set("relations", wire).set("vars", spaceex::integers(vars)).set("variables", variables);
    return cora::lean::call(request);
}

/// Whether CORA.cpp's polytope is the oracle's rows.
void aux_polytope(const std::string &name, const Polytope &P, const Json &reply, int64_t n) {
    test::check(reply.at("polytope").boolean, name + ": a polytope");
    if (reply.at("empty").boolean) {
        test::check(P.representsa("emptySet"), name + ": empty");
        return;
    }
    Json A = Json::array(), b = Json::array(), Ae = Json::array(), be = Json::array();
    for (std::size_t i = 0; i < reply.at("b").size(); ++i) {
        const bool equality = reply.at("equality")[i].boolean;
        (equality ? Ae : A).push(reply.at("A")[i]);
        (equality ? be : b).push(reply.at("b")[i]);
    }
    test::check(P.dim() == n, name + ": the dimension");
    test::check(spaceex::equal(P.A(), A) && spaceex::equal(P.b(), b), name + ": A x <= b");
    test::check(spaceex::equal(P.Ae(), Ae) && spaceex::equal(P.be(), be), name + ": Ae x == be");
}

/// Whether CORA.cpp's region is the oracle's.
void aux_same_region(const std::string &name, const Region &mine, const Json &reply, int64_t n) {
    if (std::holds_alternative<Polytope>(mine)) {
        aux_polytope(name, std::get<Polytope>(mine), reply, n);
        return;
    }
    const LevelSet &L = std::get<LevelSet>(mine);
    test::check(!reply.at("polytope").boolean && reply.at("f").size() == L.equations().size(),
                name + ": the functions of a level set");
    for (std::size_t i = 0; i < L.equations().size() && i < reply.at("f").size(); ++i) {
        test::check(test::expr::tree(L.equations()[i]) == reply.at("f")[i].text &&
                        (L.comp_ops()[i] == CompOp::eq) == reply.at("equality")[i].boolean,
                    name + ": function " + std::to_string(i));
    }
}

/// The region of a formula over the states, which stand in `index` behind other variables.
void aux_region(const std::string &formula) {
    // the variables t, x, y, z; the states are z, x, y in this order
    const std::vector<std::string> names = {"t", "x", "y", "z"};
    const std::vector<int> vars = {3, 1, 2}, index = {-1, 1, 2, 0};
    const Conjunction relations = spaceex::parse(formula, names);
    std::vector<Condition> conditions;
    for (const Relation &r : relations) {
        conditions.push_back(priv_condition(r));
    }
    aux_same_region(formula, priv_region(conditions, index, 3),
                    aux_oracle_region(relations, vars, 4), 3);
}

/// A model of the states x, z and the input u, as the cfg file finds it.
struct Model {
    Names names{{"x", "z", "u"}};
    std::vector<Component> components = {
        {{"s", {"s"}, {{"l"}}, {0, 1, 2}, {{"l", {0}, {}, {}, {}, {}}}, {}, false},
         {0, 1},
         {2},
         {},
         {{}}}};
    SpaceExModel model{.name = "m",
                       .system = LinearSys(cora::Tensor::from_data({0.0, 0.0, 0.0, 0.0}, {2, 2})),
                       .states = {"x", "z"},
                       .inputs = {"u"}};
};

/// The entry initially: the interval of the bounds.
void aux_initial(const std::string &formula) {
    Model m;
    Config config;
    config.initially = spaceex::text(formula);
    priv_apply_config(config, m.components, m.names, m.model);
    const Conjunction relations = spaceex::parse(formula, m.names.names);
    Program p;
    const Json wire = spaceex::relations(p, relations);
    Json request = spaceex::request("global.spaceexInitial", p);
    request.set("relations", wire).set("wanted", spaceex::integers({0, 1, 2}));
    const Json reply = cora::lean::call(request);
    // the bounds of CORA.cpp's sets against the oracle's
    std::vector<double> lower = m.model.initial_set->inf().data();
    std::vector<double> upper = m.model.initial_set->sup().data();
    lower.push_back(m.model.input_set->inf().data().front());
    upper.push_back(m.model.input_set->sup().data().front());
    for (std::size_t i = 0; i < 3; ++i) {
        const auto same = [&](double mine, const Json &theirs) {
            return theirs.is_null() ? std::isinf(mine)
                                    : cora::lean::Tensor::encode(mine) == theirs.text;
        };
        test::check(same(lower[i], reply.at("lo")[i]) && same(upper[i], reply.at("hi")[i]),
                    formula + ": the bounds of variable " + std::to_string(i));
    }
}

/// The entry forbidden: an unsafe set per alternative, the region of its conditions.
void aux_forbidden(const std::string &formula) {
    Model m;
    Config config;
    config.forbidden = spaceex::text(formula);
    priv_apply_config(config, m.components, m.names, m.model);
    const cora::dynamics::Lookup lookup = [&](const std::string &name, const cora::Place &) {
        return Expr::var(m.names.find(name));
    };
    const std::vector<Conjunction> clauses = priv_parse_formula(spaceex::text(formula), lookup);
    test::check(m.model.specs.size() == clauses.size(), formula + ": one set per alternative");
    for (std::size_t i = 0; i < clauses.size() && i < m.model.specs.size(); ++i) {
        const Json reply = aux_oracle_region(clauses[i], {0, 1}, 3);
        const cora::sets::Set &set = m.model.specs[i].spec.set();
        const Region mine =
            reply.at("polytope").boolean ? Region(set.as<Polytope>()) : Region(set.as<LevelSet>());
        aux_same_region(formula + " " + std::to_string(i), mine, reply, 2);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.spaceexRegion", [](oracle::Random &rnd) {
        const std::string a = std::to_string(rnd.uniform(0.1, 3.0)),
                          b = std::to_string(rnd.uniform(0.1, 3.0));
        // polytopes: opposite rows, repeated rows, constants, zero right-hand sides
        aux_region("x <= " + a + " & y >= " + b + " & x + 2 * y - z / 3 < " + a);
        aux_region("x <= " + a + " & x >= " + a + " & y <= 0 & y <= 0 & z == " + b);
        aux_region("x + y == 0 & x + y <= 0 & z <= " + a + " & z <= " + a + " & z == " + a);
        aux_region("1 <= 2 & x <= " + a);
        aux_region("2 <= 1 & x <= " + a);
        aux_region(a + " * x - " + b + " * y >= 0 & " + b + " * y - " + a + " * x >= 0");
        // level sets: opposite, repeated and rewritten functions
        aux_region("x * x + y <= " + a + " & z * y >= " + b);
        aux_region("x * y <= z & z <= x * y & x * x == " + a + " & x * x <= " + a);
        aux_region("x * y <= z & x * y <= z & x * y == z & x + (y + z) * z <= 1");
        aux_region("x * (y * z) <= 1 & x * y * z <= 1 & sin(x) <= y & y <= sin(x)");
        // the entries of a cfg file
        aux_initial("x >= " + a + " & x <= " + a + " + 1 & z == " + b + " & u >= -" + a +
                    " & u <= " + b + " * 3");
        aux_initial("x >= -1 & x <= 4 & x <= " + a + " & " + b + " * x >= -1 & 2 * z <= " + a +
                    " & -z <= " + b + " & u == 0 & x + z <= 100");
        aux_forbidden("x >= " + a + " & z <= " + b + " | x + z <= -" + a);
        aux_forbidden("x * x + z >= " + a);
    });
    return test::finish("lean spaceex sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
