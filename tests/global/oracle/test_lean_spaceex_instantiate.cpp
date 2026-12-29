// test_lean_spaceex_instantiate - the bound formulas against CORALean's substitution
//
// A component with the variables x, v, g, u is bound in a network, and that network in another one:
// a variable to another name, a parameter to a number, an input to a term. The formulas that
// priv_instantiate reads are the oracle's substitution of the bound values into the formulas over
// the component's own names (global.exprSubstitute, ExprData.eval_substituteFloat: the value of the
// new expression at a point is that of the old one at the substituted point), the values of the
// inner binds substituted by those of the outer ones first. The variables of a system are numbered
// states first, then inputs: the expressions on them are the substitution too (the outputs).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
// ORACLE: converter/spaceex2cora/phase1/step3/InstantiateBC.m
// ORACLE: converter/spaceex2cora/phase1/step3/InstantiateNC.m
// ORACLE: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
// ORACLE: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
// ORACLE: converter/spaceex2cora/phase1/step3/applyRenames.m
// ORACLE: converter/spaceex2cora/phase1/step3/resolveBinds.m
// ORACLE: converter/spaceex2cora/phase1/step2/AssignTemplate.m
// ORACLE: converter/spaceex2cora/phase1/step5/applySymMapping.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "dynamics/spaceex/private/priv.h"
#include "global/oracle/expr_program.h"
#include "global/oracle/oracle_testing.h"
#include "global/private/priv_xml.h"
#include "spaceex_oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::dynamics;
using cora::Json;
using test::spaceex::Expr;
using test::spaceex::Program;
namespace oracle = test::oracle;
namespace spaceex = test::spaceex;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's substitution of `values` into `f` equals CORA.cpp's trees `mine`.
void aux_compare(const std::string &name, const std::vector<Expr> &f,
                 const std::vector<Expr> &values, const std::vector<Expr> &mine) {
    Program p;
    const Json fs = spaceex::steps(p, f), vs = spaceex::steps(p, values);
    Json request = spaceex::request("global.exprSubstitute", p);
    request.set("f", fs).set("values", vs);
    const Json reply = cora::lean::call(request);
    test::check(mine.size() == f.size() && reply.at("trees").size() == f.size(),
                name + ": one tree per expression");
    for (std::size_t i = 0; i < mine.size(); ++i) {
        test::check(test::expr::tree(mine[i]) == reply.at("trees")[i].text,
                    name + " " + std::to_string(i) + ": the oracle's tree " +
                        reply.at("trees")[i].text);
    }
}

/// The component with its formulas as texts.
Template aux_component() {
    Template t;
    t.id = "base";
    t.parameters = {{"x"}, {"v"}, {"g"}, {"u", false, true}, {"hop", true}};
    t.locations = {{"1", "fall", spaceex::text("x' == v & v' == -g + u * x + exp(u)"),
                    spaceex::text("x >= 0 & v <= g * 2 & u * g < 3")}};
    t.transitions = {{0, 0, spaceex::text("hop"), spaceex::text("x <= 0 & v < g / 4"),
                      spaceex::text("v' == -g * v + sin(x) & x' == u - g")}};
    return t;
}

/// The network that binds `component` as `as` with the values.
Template aux_network(const std::string &id, const std::vector<std::string> &parameters,
                     const std::string &component, const std::string &as,
                     const std::vector<std::pair<std::string, std::string>> &map) {
    Template t;
    t.id = id;
    for (const std::string &p : parameters) {
        t.parameters.push_back({p, p == "hop"});
    }
    Bind bind;
    bind.component = component;
    bind.as = as;
    for (const auto &[key, value] : map) {
        bind.map.emplace_back(key, spaceex::text(value));
    }
    t.binds = {bind};
    return t;
}

/// The values that the binds `map` give the parameters `keys` over the names of the network.
std::vector<Expr> aux_values(const std::vector<std::string> &keys,
                             const std::vector<std::pair<std::string, std::string>> &map,
                             const std::vector<std::string> &around) {
    std::vector<Expr> out;
    for (const std::string &key : keys) {
        for (const auto &[k, value] : map) {
            if (k == key) {
                out.push_back(priv_parse_expression(
                    spaceex::text(value), [&](const std::string &name, const cora::Place &) {
                        for (std::size_t i = 0; i < around.size(); ++i) {
                            if (around[i] == name) {
                                return Expr::var(int(i));
                            }
                        }
                        test::check(false, "unknown name " + name);
                        return Expr(0.0);
                    }));
            }
        }
    }
    return out;
}

/// The formulas of the component over its own names, in the order of aux_read.
std::vector<Expr> aux_local() {
    const std::vector<std::string> own = {"x", "v", "g", "u"};
    const LocationText loc = aux_component().locations.front();
    const TransitionText tr = aux_component().transitions.front();
    std::vector<Expr> out;
    for (const Relation &r : spaceex::parse(loc.flow.text, own)) {
        out.push_back(r.rhs.value);
    }
    for (const std::string &formula : {loc.invariant.text, tr.guard.text}) {
        for (const Relation &r : spaceex::parse(formula, own)) {
            const bool turned = r.compare == Compare::gt || r.compare == Compare::ge;
            out.push_back(turned ? r.rhs.value - r.lhs.value : r.lhs.value - r.rhs.value);
        }
    }
    for (const Relation &r : spaceex::parse(tr.assignment.text, own)) {
        out.push_back(r.rhs.value);
    }
    return out;
}

/// The formulas that priv_instantiate has read.
std::vector<Expr> aux_read(const Instance &instance) {
    const Mode &mode = instance.modes.front();
    std::vector<Expr> out;
    out.reserve(mode.flow.size());
    for (const Assignment &a : mode.flow) {
        out.push_back(a.value);
    }
    for (const Condition &c : mode.invariant) {
        out.push_back(c.f);
    }
    for (const Condition &c : mode.jumps.front().guard) {
        out.push_back(c.f);
    }
    for (const Assignment &a : mode.jumps.front().reset) {
        out.push_back(a.value);
    }
    return out;
}

/// The network of two levels with random numbers in its binds.
void aux_instantiate(oracle::Random &rnd) {
    const auto number = [&](double lo, double hi) { return std::to_string(rnd.uniform(lo, hi)); };
    // 1. the binds: into the component, and into the network around it
    const std::vector<std::pair<std::string, std::string>> inner = {
        {"x", "p"}, {"v", "q"}, {"g", number(1.0, 10.0)}, {"u", "2 * w - r / 4"}, {"hop", "hop"}};
    const std::vector<std::pair<std::string, std::string>> outer = {
        {"p", "a"}, {"q", "b"}, {"w", number(0.1, 2.0) + " * c"}, {"r", "d + 0.5"}, {"hop", "hop"}};
    const std::vector<std::string> middle = {"p", "q", "w", "r"}, root = {"a", "b", "c", "d"};
    const std::vector<Template> templates = {
        aux_component(), aux_network("net", {"p", "q", "w", "r", "hop"}, "base", "ball", inner),
        aux_network("root", {"a", "b", "c", "d", "hop"}, "net", "n", outer)};
    Names names;
    const std::vector<Instance> instances = priv_instantiate(templates, 2, names);
    test::check(names.names == root, "the variables are those of the root");
    // 2. the values of the component's names: the inner ones through the outer ones
    const std::vector<Expr> first = aux_values({"x", "v", "g", "u"}, inner, middle);
    const std::vector<Expr> second = aux_values(middle, outer, root);
    const std::vector<Expr> values = cora::tensor::substitute(first, second);
    aux_compare("binds of two levels", first, second, values);
    // 3. the formulas
    aux_compare("formulas", aux_local(), values, aux_read(instances.front()));
}

/// The outputs of a system are the substitution of its states and inputs into the formulas.
void aux_symbols(oracle::Random &rnd) {
    const std::vector<std::string> names_ = {"v", "u", "x", "y"};
    Names names{names_};
    const double k = rnd.uniform(0.5, 3.0);
    // x' = -x * x + u * v, v' = x, y = x * u - k * sin(v); global order v, u, x, y
    const Expr v = Expr::var(0), u = Expr::var(1), x = Expr::var(2);
    Mode mode{"l", {0}, {{2, -x * x + u * v, {}}, {0, x, {}}}, {}, {}, {}};
    const Expr y = x * u - k * sin(v);
    Component c{{"s", {"s"}, {{"l"}}, {0, 1, 2, 3}, {mode}, {}, false}, {2, 0}, {1}, {3}, {{y}}};
    const SpaceExModel model = priv_formalize({c}, names, "m", false);
    test::check(std::holds_alternative<NonlinearSys>(model.system), "a nonlinear system");
    // the states x, v and then the input u
    const std::vector<Expr> values = {Expr::var(1), Expr::var(2), Expr::var(0), Expr(0.0)};
    aux_compare("symbols", {y}, values, model.output);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.exprSubstitute", [](oracle::Random &rnd) {
        for (int i = 0; i < 4; ++i) {
            aux_instantiate(rnd);
            aux_symbols(rnd);
        }
    });
    return test::finish("lean spaceex instantiate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
