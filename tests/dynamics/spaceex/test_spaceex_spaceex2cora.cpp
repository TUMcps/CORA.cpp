// test_spaceex_spaceex2cora - the parts of a SpaceEx model, checked by hand
//
// Small models written here: formulas, binds with constants, terms and labels, local variables of
// two instances, outputs, empty invariants, synchronized products and roots.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: converter/spaceex2cora/spaceex2cora.m
// CORA: converter/spaceex2cora/phase1/SX2structHA.m
// CORA: converter/spaceex2cora/phase1/step1/xml2struct.m
// CORA: converter/spaceex2cora/phase1/step2/ParseTemplates.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeBaseComponent.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeNetworkComponent.m
// CORA: converter/spaceex2cora/phase1/step2/CollectVariables.m
// CORA: converter/spaceex2cora/phase1/step2/AssignTemplate.m
// CORA: converter/spaceex2cora/phase1/step2/parseCondition.m
// CORA: converter/spaceex2cora/phase1/auxiliary/parseAssignment.m
// CORA: converter/spaceex2cora/phase1/auxiliary/splitByAmpersand.m
// CORA: converter/spaceex2cora/phase1/auxiliary/str2symbolic.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateBC.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateNC.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
// CORA: converter/spaceex2cora/phase1/step3/applyRenames.m
// CORA: converter/spaceex2cora/phase1/step3/resolveBinds.m
// CORA: converter/spaceex2cora/phase1/step4/createBClist.m
// CORA: converter/spaceex2cora/phase1/step4/ProductMerge.m
// CORA: converter/spaceex2cora/phase1/step4/automatonProduct.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesFlat.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesParallel.m
// CORA: converter/spaceex2cora/phase1/step5/applySymMapping.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSys.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m
// CORA: converter/spaceex2cora/phase1/step5/eq2set.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatrices.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m
// CORA: converter/spaceex2cora/phase1/step5/FormalizeBaseComponent.m
// CORA: converter/spaceex2cora/phase2/StructHA2file.m
// CORA: converter/spaceex2cora/phase2/data2NonLinSys.m
// CORA: converter/spaceex2cora/phase2/data2ParallelHA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "spaceex_testing.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Models ------------------------------------------------------------------------------------------

/// The parameters of the names, those that end in ! as labels.
std::string params(const std::vector<std::string> &names) {
    std::string out;
    for (const std::string &n : names) {
        const bool label = n.back() == '!';
        out += "<param name=\"" + (label ? n.substr(0, n.size() - 1) : n) + "\" type=\"" +
               (label ? "label" : "real") + "\" local=\"false\"/>\n";
    }
    return out;
}

/// A location with a flow and an invariant.
std::string location(int id, const std::string &flow, const std::string &invariant = "") {
    return "<location id=\"" + std::to_string(id) + "\" name=\"l" + std::to_string(id) + "\">" +
           (invariant.empty() ? "" : "<invariant><![CDATA[" + invariant + "]]></invariant>") +
           "<flow><![CDATA[" + flow + "]]></flow></location>\n";
}

/// A transition with a guard, an assignment and a label.
std::string transition(int from, int to, const std::string &guard,
                       const std::string &assignment = "", const std::string &label = "") {
    const auto element = [](const std::string &name, const std::string &text) {
        return text.empty() ? "" : "<" + name + "><![CDATA[" + text + "]]></" + name + ">";
    };
    return "<transition source=\"" + std::to_string(from) + "\" target=\"" + std::to_string(to) +
           "\">" + element("label", label) + element("guard", guard) +
           element("assignment", assignment) + "</transition>\n";
}

/// A component with the content.
std::string component(const std::string &id, const std::string &content) {
    return "<component id=\"" + id + "\">\n" + content + "</component>\n";
}

/// A bind of a component: pairs key, value.
std::string bind(const std::string &id, const std::string &as,
                 const std::vector<std::pair<std::string, std::string>> &map) {
    std::string out = "<bind component=\"" + id + "\" as=\"" + as + "\">";
    for (const auto &[key, value] : map) {
        out += "<map key=\"" + key + "\">" + value + "</map>";
    }
    return out + "</bind>\n";
}

/// The model of the components.
SpaceExModel convert(const std::string &components, bool parallel = true,
                     const std::string &root = "", bool urgent = false) {
    const test::TempFile file("model.xml",
                              "<?xml version=\"1.0\"?>\n<!-- a test -->\n<sspaceex>\n" +
                                  components + "</sspaceex>\n");
    return spaceex2cora(file.path(), parallel, root, "", "", urgent);
}

/// The value of the flow x' = <formula> of one state x and one input u at (x, u).
double value(const std::string &formula, double x, double u) {
    const SpaceExModel m = convert(component(
        "c", params({"x", "u"}) + location(1, "x' == " + formula + " + 0*x + 0*u + x*u")));
    const auto &f = std::get<NonlinearSys>(m.system).expressions().front();
    return f.eval({x, u}) - x * u;
}


// Tests -------------------------------------------------------------------------------------------

/// The terms of a formula, their order of operations and functions.
void formulas() {
    check(close(value("1 + 2*x - u/4", 3, 2), 6.5), "+ - * /");
    check(close(value("-x^2", 3, 0), -9), "a sign binds less than ^");
    check(close(value("2^3^2", 0, 0), 64), "^ binds from the left, as in MATLAB");
    check(close(value("x^-1 + x^0.5", 4, 0), 2.25), "negative and real exponents");
    check(close(value("2^x", 3, 0), 8), "a power of a number");
    check(close(value("pow(x, 2) - 1.5e1", 4, 0), 1), "pow and an exponent of ten");
    check(close(value("2*-x + +u", 1, 5), 3), "signs behind an operator");
    // parentheses, then every function by its value
    check(close(value("((x + 1))*(u - (2 - x))", 2, 3), 9), "parentheses");
    check(close(value("sin(x) + cos(u) + tan(0.5) + exp(x) + sqrt(u) + log(u) + ln(x) + log10(u)",
                      0.4, 1.7),
                std::sin(0.4) + std::cos(1.7) + std::tan(0.5) + std::exp(0.4) + std::sqrt(1.7) +
                    std::log(1.7) + std::log(0.4) + std::log10(1.7)),
          "functions");
    check(close(value("asin(x) + acos(x) + atan(u) + sinh(x) + cosh(x) + tanh(u) + asinh(u) + "
                      "acosh(u) + atanh(x)",
                      0.4, 1.7),
                std::asin(0.4) + std::acos(0.4) + std::atan(1.7) + std::sinh(0.4) + std::cosh(0.4) +
                    std::tanh(1.7) + std::asinh(1.7) + std::acosh(1.7) + std::atanh(0.4)),
          "inverse and hyperbolic functions");
    check(close(value("pi", 0, 0), std::acos(-1.0)), "pi");
}

/// Names that MATLAB reads as the imaginary unit are plain variables; an affine flow is linear.
void linear() {
    const SpaceExModel m =
        convert(component("c", params({"i", "j", "I", "k"}) +
                                   location(1, "i' == -(3*i - j)/4 + sin(0)*j && j' = 2*(I + 1) & ",
                                            "k == i + 2*j")));
    const Location &loc = std::get<HybridAutomaton>(m.system).locations().at(0);
    const auto &sys = std::get<LinearSys>(loc.flow());
    check(m.states == std::vector<std::string>{"i", "j"} &&
              m.inputs == std::vector<std::string>{"I"},
          "states and inputs by the flow");
    check(close(sys.A(), {-0.75, 0.25, 0, 0}) && close(*sys.B(), {0, 2}), "A and B");
    check(loc.transitions().empty() && close(loc.c(), {0, 2}), "the location holds the offset c");
    check(m.components[0].outputs == std::vector<std::string>{"k"} && sys.C() &&
              close(*sys.C(), {1, 2}),
          "the output k == i + 2 j");
}

/// Binds: a constant (also as an exponent), a term, a renamed variable, a network in a network.
void binds() {
    const std::string base =
        component("plant", params({"x", "v", "a", "p", "s"}) +
                               location(1, "x' == v^p + s & v' == -a & a' == 0"));
    const std::string inner = component(
        "inner", params({"pos", "g"}) + "<param name=\"v\" type=\"real\" local=\"true\"/>\n" +
                     bind("plant", "b",
                          {{"x", "pos"}, {"v", "v"}, {"a", "g"}, {"p", "3"}, {"s", "2*g + pos"}}));
    const std::string outer = component(
        "outer", params({"h1", "h2"}) + bind("inner", "one", {{"pos", "h1"}, {"g", "9.81"}}) +
                     bind("inner", "two", {{"pos", "h2"}, {"g", "1.62"}}));
    const SpaceExModel m = convert(base + inner + outer, false);
    // the local v of the second instance is not that of the first
    check(m.states == std::vector<std::string>({"h1", "h2", "v", "outer.two.v"}),
          "a local variable per instance");
    const std::vector<double> f =
        test::values_at(std::get<NonlinearSys>(m.system).expressions(), {1, 2, 3, 4});
    check(test::same_numbers(f, {27 + 19.62 + 1, 64 + 3.24 + 2, -9.81, -1.62}),
          "constants and terms bound over two levels");
    check(m.components[0].name == "outer.one.b X outer.two.b", "the names of the instances");
    // another root is a system of its own
    const SpaceExModel alone = convert(base + inner + outer, true, "inner");
    check(alone.states == std::vector<std::string>({"pos", "v", "g"}) &&
              alone.components.size() == 1,
          "the root component");
}

/// Outputs: a definition in either direction, a chain, and its use in flows and guards.
void outputs() {
    const SpaceExModel m =
        convert(component("c", params({"x", "y", "z"}) +
                                   location(1, "x' == -y", "2*x + 1 == y & 3*z - y == x & y <= 5") +
                                   transition(1, 1, "z >= 2", "x := y")));
    const Location &loc = std::get<HybridAutomaton>(m.system).locations().front();
    const auto &sys = std::get<LinearSys>(loc.flow());
    check(close(sys.A(), {-2.0}) && close(loc.c(), {-1.0}), "the flow with y = 2 x + 1");
    check(m.components[0].outputs == std::vector<std::string>({"y", "z"}), "the outputs y and z");
    check(test::same_numbers(test::output_values(loc, {4}), {9, 13.0 / 3}),
          "their values, z = (x + y) / 3");
    // y <= 5 is x <= 2; z >= 2 is x >= 5/3
    const auto &inv = std::get<Polytope>(loc.invariant());
    check(inv.contains(test::vec({2.0})).all() && !inv.contains(test::vec({2.01})).all(),
          "a condition on an output (CORA drops it)");
    const auto &guard = std::get<Polytope>(loc.transitions()[0].guard());
    check(guard.contains(test::vec({1.7})).all() && !guard.contains(test::vec({1.6})).all() &&
              !guard.contains(test::vec({2.1})).all(),
          "the guard inside the invariant");
    const auto &reset = std::get<LinearReset>(loc.transitions()[0].reset());
    check(close(reset.A(), {2.0}) && close(*reset.c(), {1.0}), "the reset x := 2 x + 1");
}

/// The invariant of the location left by the guards with urgent jumps, where the model gives none.
Region left_by(const std::vector<std::string> &guards, const std::string &invariant = "") {
    std::string jumps;
    for (const std::string &g : guards) {
        jumps += transition(1, 1, g);
    }
    const SpaceExModel m = convert(
        component("c", params({"x"}) + location(1, "x' == 1", invariant) + jumps), true, "", true);
    return std::get<HybridAutomaton>(m.system).locations().front().invariant();
}

/// With urgent jumps an empty invariant is the complement of the guards.
void empty_invariants() {
    const auto holds = [](const Region &r, double x) {
        return std::get<Polytope>(r).contains(test::vec({x})).all();
    };
    const Region below = left_by({"x >= 5"});
    check(holds(below, 5) && holds(below, -9) && !holds(below, 5.1), "x <= 5 until x >= 5");
    const Region between = left_by({"x > 5", "x < 1"});
    check(holds(between, 1) && holds(between, 5) && !holds(between, 0.9), "between two guards");
    check(test::is_empty(std::get<Polytope>(left_by({"x >= 5", "x < 5"}))),
          "guards everywhere: empty");
    check(test::is_empty(std::get<Polytope>(left_by({""}))), "no guard: the run leaves at once");
    check(holds(left_by({"x >= 5"}, "true"), 9), "the invariant true is the whole space");
    check(holds(left_by({"x >= 5 & x <= 6"}), 5.5), "several conditions leave the space");
    check(test::is_empty(std::get<Polytope>(left_by({"x >= 5"}, "false"))),
          "the invariant false is empty");
    // a level set: the complement of x^2 >= 4
    const auto disc = std::get<LevelSet>(left_by({"x^2 >= 4"}));
    check(disc.contains(test::vec({1.9})).all() && !disc.contains(test::vec({2.1})).all(),
          "a nonlinear guard");
}

/// Two automata on one label jump together in the product, those on other labels alone.
void synchronized_product() {
    const std::string a =
        component("a", params({"x", "go!", "own!"}) + location(1, "x' == 1") +
                           location(2, "x' == 2") + transition(1, 2, "x >= 1", "x := 0", "go") +
                           transition(2, 1, "x >= 2", "", "own"));
    const std::string b =
        component("b", params({"y", "start!"}) + location(1, "y' == 3") + location(2, "y' == 4") +
                           transition(1, 2, "y >= 5", "y := 7", "start"));
    const std::string net =
        component("net", params({"x", "y", "go!"}) + bind("a", "a1", {{"x", "x"}, {"go", "go"}}) +
                             bind("b", "b1", {{"y", "y"}, {"start", "go"}}));
    const SpaceExModel flat = convert(a + b + net, false);
    const std::vector<Location> &l = std::get<HybridAutomaton>(flat.system).locations();
    check(l.size() == 4 && l[1].name() == "l1 X l2", "a location per pair");
    // (1, 1) jumps to (2, 2) with both guards and both resets; CORA jumps one by one
    check(l[0].transitions().size() == 1 && l[0].transitions()[0].target() == 3, "together");
    const auto &reset = std::get<LinearReset>(l[0].transitions()[0].reset());
    check(close(reset.A(), {0, 0, 0, 0}) && close(*reset.c(), {0, 7}), "both resets");
    // (1, 2) waits for a jump of b that location 2 does not have
    check(l[1].transitions().empty(), "a label without a partner blocks");
    check(l[2].transitions().size() == 1 && l[2].transitions()[0].target() == 0, "alone");
    // the parallel automaton has the labels of the network
    const auto parallel = std::get<ParallelHybridAutomaton>(convert(a + b + net).system);
    check(parallel.components()[1].locations()[0].transitions()[0].label() == "go",
          "a renamed label (CORA keeps the name of the template)");
    check(parallel.location_product({0, 0}).transitions().size() == 1, "one joint jump");
}

/// Two global inputs stay two, and an output with offset and feedthrough reaches its reader.
void parallel_inputs() {
    const std::string a =
        component("a", params({"x", "u", "y"}) + location(1, "x' == -x + u", "y == 2*x + 3*u + 1"));
    const std::string b = component("b", params({"z", "w", "v"}) + location(1, "z' == w + 5*v"));
    const std::string net =
        component("net", params({"x", "z", "u1", "u2", "y"}) +
                             bind("a", "a1", {{"x", "x"}, {"u", "u1"}, {"y", "y"}}) +
                             bind("b", "b1", {{"z", "z"}, {"w", "y"}, {"v", "u2"}}));
    const SpaceExModel m = convert(a + b + net);
    check(m.inputs == std::vector<std::string>({"u1", "u2"}), "two global inputs (CORA: one)");
    const MergedFlow f = std::get<ParallelHybridAutomaton>(m.system).merge_flows({0, 0});
    const auto &sys = std::get<LinearSys>(f.flow);
    check(close(sys.A(), {-1, 0, 2, 0}) && close(*sys.B(), {1, 0, 3, 5}) && close(*f.c, {0, 1}),
          "z' = 2 x + 3 u1 + 1 + 5 u2");
}

/// Conditions on inputs are dropped, which leaves the invariant and the guards larger and forces no
/// jump, also where the jumps are urgent. Without an invariant a run may stay, unless they are.
void conditions_on_inputs() {
    const auto invariant = [](const std::string &inv, const std::string &guard,
                              bool urgent = true) {
        const SpaceExModel m =
            convert(component("c", params({"x", "u"}) + location(1, "x' == u", inv) +
                                       transition(1, 1, guard)),
                    true, "", urgent);
        const Location &loc = std::get<HybridAutomaton>(m.system).locations().at(0);
        return std::pair(std::get<Polytope>(loc.invariant()),
                         std::get<Polytope>(loc.transitions()[0].guard()));
    };
    const Polytope from_5(Tensor::from_data({-1}, {1, 1}), test::vec({-5}));
    const auto [all, guard] = invariant("u <= 1", "x >= 5");
    check(all.contains(test::vec({100})).all() && test::same_polytope(guard, from_5),
          "an invariant on the input is the whole space (CORA: x <= 5)");
    // no invariant: urgent jumps leave the location where a guard on the states alone holds
    const auto [stay, larger] = invariant("", "x >= 5 & u >= 1");
    check(stay.contains(test::vec({100})).all() && test::same_polytope(larger, from_5),
          "a guard that also waits for the input forces no jump");
    check(!invariant("", "x >= 5").first.contains(test::vec({6})).all(),
          "urgent without an invariant, as CORA");
    check(invariant("", "x >= 5", false).first.contains(test::vec({6})).all(),
          "without an invariant a run may stay");
    check(invariant("true", "x >= 5").first.contains(test::vec({6})).all(), "true lets a run stay");
}

/// A valid call without the checks gives the same.
void checks_off() {
    ChecksScope off(false);
    const auto sys = std::get<LinearSys>(test::load("test_linear1").system);
    check(close(sys.A(), {2, 1, 4, -3}), "test_linear1 with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    set_warning_handler([](const Message &) {});
    formulas();
    linear();
    binds();
    outputs();
    empty_invariants();
    synchronized_product();
    parallel_inputs();
    conditions_on_inputs();
    checks_off();
    return test::finish("spaceex2cora: the parts of a model");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
