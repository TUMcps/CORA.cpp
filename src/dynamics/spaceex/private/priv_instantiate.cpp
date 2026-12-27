// priv_instantiate - the base components of a network with their variables bound
//
// From the root down, each bind gives the parameters of a component values in the variables of the
// network around it: another variable, a number, or a term. The formulas of a base component are
// read with these values, so a constant is a number and a renamed variable the global one. A
// parameter that no bind mentions is a variable of its own, with its name if that is free, else
// with the path of the component in front; labels likewise.
//
// Models in use forget to declare names. A variable with a derivative is then local, one of a
// condition no state (its condition is ignored later) or, behind an output, an input; both are
// warnings. A label keeps its name in the whole network.
//
// Errors are raised by priv_fail (CORA_FAIL with the file and the line in front of the message):
// Error::converter_issue for an unknown component, a component inside itself, a bind of an unknown
// parameter and an unknown variable in a flow or an assignment.
//
// Syntax:
//           instances = priv_instantiate(templates, root, names);
//
// Inputs:
//           templates - the components of the file
//           root - the position of the root component
//
// Outputs:
//           instances - the base components, in the order of a breadth-first search
//           names - the global variables, those of the root first
//
// See also: priv_templates, priv_product

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Mark Wetzlinger
// CORA: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateBC.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateNC.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
// CORA: converter/spaceex2cora/phase1/step3/applyRenames.m
// CORA: converter/spaceex2cora/phase1/step3/resolveBinds.m
// CORA: converter/spaceex2cora/phase1/step2/AssignTemplate.m
// CORA: converter/spaceex2cora/phase1/step4/createBClist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <set>
#include <string>
#include <utility>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The values of the parameters --------------------------------------------------------------------

/// How deep networks may be nested and how many components they may hold.
constexpr std::size_t kMaxDepth = 50, kMaxInstances = 10000;

/// What the parameters of a component stand for: terms of the global variables and labels.
struct Scope {
    std::string path;
    std::size_t depth = 0;
    std::map<std::string, Expr> values;
    std::map<std::string, std::string> labels;
    std::vector<int> undeclared; // variables that the component uses but does not declare
};

/// What the walk through the network has met: the variables and the labels in use.
struct Network {
    const std::vector<Template> &templates;
    Names &names;
    std::set<std::string> labels;
};

/// A component of the network that is still to be read.
struct Open {
    const Template *component;
    Scope scope;
};

/// The value of a name in a component; pi is known, any other name must be a parameter.
Expr aux_value(const Template &t, const Scope &scope, const std::string &name, const Place &place) {
    const auto found = scope.values.find(name);
    if (found != scope.values.end()) {
        return found->second;
    }
    if (name == "pi") {
        return std::numbers::pi;
    }
    priv_fail(Error::converter_issue, place,
              "the variable '" + name + "' is no parameter of the component '" + t.id + "'");
}

/// The name of a label that nothing binds: its own if that is free, else with the path in front.
std::string aux_own_label(const std::string &name, const std::string &path, Network &net) {
    std::string out = net.labels.contains(name) ? path + "." + name : name;
    net.labels.insert(out);
    return out;
}

/// A new variable of the component: its own name if that is free, else with the path in front.
void aux_own_variable(const std::string &name, Scope &scope, Network &net) {
    const bool taken = net.names.find(name) >= 0;
    const int v = net.names.add(taken ? scope.path + "." + name : name);
    scope.values.emplace(name, Expr::var(v));
}

/// The parameters of the component without a value, as variables and labels of its own.
void aux_own_parameters(const Template &t, Scope &scope, Network &net) {
    for (const Parameter &p : t.parameters) {
        if (p.is_label && !scope.labels.contains(p.name)) {
            scope.labels[p.name] = aux_own_label(p.name, scope.path, net);
        } else if (!p.is_label && !scope.values.contains(p.name)) {
            aux_own_variable(p.name, scope, net);
        }
    }
}

/// The scope of the component that `bind` puts into the network with the scope `around`.
Scope aux_bound(const Template &network, const Scope &around, const Bind &bind,
                const Template &component) {
    Scope scope{around.path + "." + bind.as, around.depth + 1, {}, {}, {}};
    const Lookup lookup = [&](const std::string &name, const Place &place) {
        return aux_value(network, around, name, place);
    };
    for (const auto &[key, value] : bind.map) {
        const auto p = std::find_if(component.parameters.begin(), component.parameters.end(),
                                    [&](const Parameter &q) { return q.name == key; });
        if (p == component.parameters.end()) {
            priv_fail(Error::converter_issue, value.place,
                      "the component '" + component.id + "' has no parameter '" + key + "'");
        }
        // a label takes the name of a label, a variable the value of a term
        if (p->is_label) {
            const auto label = around.labels.find(value.text);
            if (label == around.labels.end()) {
                priv_fail(Error::converter_issue, value.place,
                          "the label '" + value.text + "' is no parameter of the component '" +
                              network.id + "'");
            }
            scope.labels[key] = label->second;
        } else {
            scope.values.insert_or_assign(key, priv_parse_expression(value, lookup));
        }
    }
    return scope;
}


// The formulas ------------------------------------------------------------------------------------

/// The one alternative of a formula of the model; several are refused.
Conjunction aux_conjunction(const Text &text, const Lookup &lookup, const char *what) {
    const std::vector<Conjunction> clauses = priv_parse_formula(text, lookup);
    if (clauses.size() > 1) {
        priv_fail(Error::not_supported, text.place,
                  std::string(what) + " with alternatives (|) is not supported: use one transition "
                                      "or location per alternative");
    }
    for (const Relation &r : clauses.front()) {
        if (r.is_location) {
            priv_fail(Error::not_supported, r.source.place,
                      std::string("loc(...) stands in ") + what + ", it belongs into a cfg file");
        }
    }
    return clauses.front();
}

/// The conditions of an invariant or a guard.
std::vector<Condition> aux_conditions(const Text &text, const Lookup &lookup, const char *what) {
    std::vector<Condition> out;
    for (const Relation &r : aux_conjunction(text, lookup, what)) {
        if (r.lhs.primed || r.rhs.primed) {
            priv_fail(Error::converter_issue, r.source.place,
                      std::string("a primed variable stands in ") + what + ": '" + r.source.text +
                          "'");
        }
        out.push_back(priv_condition(r));
    }
    return out;
}


// Assignments -------------------------------------------------------------------------------------

/// The assignment of a relation x' == value; `needs_prime` for a flow, whose variables may not
/// stand without a prime.
Assignment aux_assignment(const Relation &r, bool needs_prime, const char *what) {
    const bool turned = !r.lhs.primed && r.rhs.primed;
    const Side &left = turned ? r.rhs : r.lhs, &right = turned ? r.lhs : r.rhs;
    if (r.compare != Compare::eq) {
        priv_fail(Error::not_supported, r.source.place,
                  std::string(what) + " must assign one value (x' == ...), '" + r.source.text +
                      "' gives a range: write it with an input");
    }
    if (needs_prime && !left.primed) {
        priv_fail(Error::converter_issue, r.source.place,
                  std::string(what) + " has '" + r.source.text +
                      "' without a prime: write x' == ... for a derivative, and an equation "
                      "between variables into the invariant");
    }
    if (right.primed) {
        priv_fail(Error::not_supported, r.source.place,
                  std::string(what) + " relates two primed variables: '" + r.source.text + "'");
    }
    return {left.variable, right.value, r.source.place};
}

/// The assignments of a flow or a reset. One to a constant may only keep it: derivative 0, or the
/// value it has.
std::vector<Assignment> aux_assignments(const Text &text, const Lookup &lookup, bool is_flow) {
    const char *what = is_flow ? "the flow" : "the assignment";
    std::vector<Assignment> out;
    for (const Relation &r : aux_conjunction(text, lookup, what)) {
        if (r.compare == Compare::always) {
            continue;
        }
        if (r.compare == Compare::never) {
            priv_warn(Warning::fallback, r.source.place,
                      std::string(what) + " is false: no time passes; read as a flow that stands "
                                          "still");
            continue;
        }
        // a variable is assigned once, a constant only what it is
        const Assignment a = aux_assignment(r, is_flow, what);
        if (a.variable < 0) {
            const Expr &kept = r.lhs.primed || !r.rhs.primed ? r.lhs.value : r.rhs.value;
            const auto to = priv_affine(a.value - (is_flow ? Expr(0.0) : kept));
            if (!to || !to->a.empty() || to->c != 0.0) {
                priv_fail(Error::converter_issue, a.place,
                          std::string(what) +
                              " changes a parameter that is bound to a constant or "
                              "a term: '" +
                              r.source.text + "'");
            }
            continue;
        }
        for (const Assignment &other : out) {
            if (other.variable == a.variable) {
                priv_fail(Error::converter_issue, a.place,
                          std::string(what) + " assigns a variable twice: '" + r.source.text + "'");
            }
        }
        out.push_back(a);
    }
    return out;
}


// The components ----------------------------------------------------------------------------------

/// The label of a transition in the names of the network; an undeclared one keeps its name.
std::string aux_label(const Text &label, const Scope &scope) {
    if (label.text.empty()) {
        return "";
    }
    const auto found = scope.labels.find(label.text);
    return found != scope.labels.end() ? found->second : label.text;
}

/// Gives the variables that the flows of the component assign without a declaration to its scope.
void aux_undeclared(const Template &t, Scope &scope, Network &net) {
    std::vector<std::string> unknown;
    const auto first = int(net.names.names.size());
    const Lookup lookup = [&](const std::string &name, const Place &) {
        const auto found = scope.values.find(name);
        if (found != scope.values.end()) {
            return found->second;
        }
        unknown.push_back(name);
        return Expr::var(first + int(unknown.size()) - 1);
    };
    // a primed name without a value is a variable of the component
    for (const LocationText &loc : t.locations) {
        unknown.clear();
        const std::vector<Conjunction> flow = priv_parse_formula(loc.flow, lookup);
        for (const Relation &r : flow.front()) {
            const int i = r.lhs.primed ? r.lhs.variable - first : -1;
            if (i < 0 || scope.values.contains(unknown[std::size_t(i)])) {
                continue;
            }
            const std::string &name = unknown[std::size_t(i)];
            priv_warn(Warning::fallback, r.source.place,
                      "the component '" + t.id + "' does not declare '" + name +
                          "', which its flow changes: taken as a local variable");
            aux_own_variable(name, scope, net);
            scope.undeclared.push_back(scope.values.at(name).view().index);
        }
    }
}

/// The global variables of the parameters, in their order, each once.
std::vector<int> aux_variables(const Template &t, const Scope &scope) {
    std::vector<int> out;
    for (const Parameter &p : t.parameters) {
        if (p.is_label) {
            continue;
        }
        for (const int v : priv_variables(scope.values.at(p.name))) {
            if (std::find(out.begin(), out.end(), v) == out.end()) {
                out.push_back(v);
            }
        }
    }
    out.insert(out.end(), scope.undeclared.begin(), scope.undeclared.end());
    return out;
}

/// The base component with its formulas read in its scope.
Instance aux_instance(const Template &t, Scope scope, Network &net) {
    aux_undeclared(t, scope, net);
    const Lookup lookup = [&](const std::string &name, const Place &place) {
        return aux_value(t, scope, name, place);
    };
    // a condition may name a variable that nothing declares or changes
    const Lookup in_condition = [&](const std::string &name, const Place &place) {
        if (!scope.values.contains(name) && name != "pi") {
            priv_warn(Warning::ignored_input, place,
                      "the component '" + t.id + "' does not declare '" + name +
                          "' of a condition");
            aux_own_variable(name, scope, net);
            scope.undeclared.push_back(scope.values.at(name).view().index);
        }
        return aux_value(t, scope, name, place);
    };
    Instance out{scope.path, {scope.path}, {{}}, {}, {}, {}, t.hybrid};
    // an input that the file declares, unless it is bound to a term
    for (const Parameter &p : t.parameters) {
        if (p.is_input && !p.is_label) {
            const tensor::ExprView v = scope.values.at(p.name).view();
            if (v.op == tensor::ExprOp::var) {
                out.declared_inputs.insert(v.index);
            }
        }
    }
    // the locations with their flows and invariants
    for (std::size_t l = 0; l < t.locations.size(); ++l) {
        const LocationText &loc = t.locations[l];
        out.part_locations.front().push_back(loc.name);
        out.modes.push_back({loc.name,
                             {int64_t(l)},
                             aux_assignments(loc.flow, lookup, true),
                             aux_conditions(loc.invariant, in_condition, "the invariant"),
                             {},
                             loc.flow.place});
    }
    // the transitions at the locations they leave
    for (const TransitionText &tr : t.transitions) {
        out.modes[std::size_t(tr.source)].jumps.push_back(
            {tr.target, aux_label(tr.label, scope),
             aux_conditions(tr.guard, in_condition, "the guard"),
             aux_assignments(tr.assignment, lookup, false), tr.assignment.place});
    }
    // the variables with those that the conditions brought along
    out.variables = aux_variables(t, scope);
    return out;
}

/// The components of a network, their parameters bound, added to the list of the open ones.
void aux_open_components(const Open &network, Network &net, std::vector<Open> &open) {
    if (network.scope.depth >= kMaxDepth) {
        priv_fail(Error::converter_issue, network.component->place,
                  "the component '" + network.component->id +
                      "' contains itself, or networks are nested too deeply");
    }
    for (const Bind &bind : network.component->binds) {
        const auto t = std::find_if(net.templates.begin(), net.templates.end(),
                                    [&](const Template &c) { return c.id == bind.component; });
        if (t == net.templates.end()) {
            priv_fail(Error::converter_issue, bind.place,
                      "the component '" + bind.component + "' is not defined in this file");
        }
        if (open.size() >= kMaxInstances) {
            priv_fail(Error::not_supported, bind.place, "the network has too many components");
        }
        open.push_back({&*t, aux_bound(*network.component, network.scope, bind, *t)});
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int Names::find(const std::string &name) const {
    // 1. the position of the name
    const auto at = std::find(names.begin(), names.end(), name);
    return at == names.end() ? -1 : int(at - names.begin());
}

int Names::add(const std::string &name) {
    // 1. the name
    std::string free = name;
    // 2. or the first free one with a number behind it
    for (int i = 2; find(free) >= 0; ++i) {
        free = name + "_" + std::to_string(i);
    }
    // 3. the variable behind the others
    names.push_back(free);
    return int(names.size()) - 1;
}

Condition priv_condition(const Relation &r) {
    // 1. the words true and false: -1 <= 0 and 1 <= 0
    if (r.compare == Compare::always || r.compare == Compare::never) {
        return {Expr(r.compare == Compare::always ? -1.0 : 1.0), false, false, -1, r.source};
    }
    // 2. lhs - rhs, or for > and >= rhs - lhs
    const bool turned = r.compare == Compare::gt || r.compare == Compare::ge;
    Condition c{turned ? r.rhs.value - r.lhs.value : r.lhs.value - r.rhs.value,
                r.compare == Compare::eq, r.compare == Compare::lt || r.compare == Compare::gt, -1,
                r.source};
    // 3. a variable alone on one side of ==
    if (c.equality) {
        c.bare = r.lhs.variable >= 0 ? r.lhs.variable : r.rhs.variable;
    }
    // 4. the condition f ~ 0
    return c;
}

std::vector<Instance> priv_instantiate(const std::vector<Template> &templates, std::size_t root,
                                       Names &names) {
    // 1. the root, whose parameters are the first variables
    Network net{templates, names, {}};
    std::vector<Instance> out;
    std::vector<Open> open = {{&templates[root], Scope{templates[root].id, 0, {}, {}, {}}}};
    // 2. every component in the order in which the search meets it
    for (std::size_t i = 0; i < open.size(); ++i) {
        // 2.a parameters without a value are variables of their own
        aux_own_parameters(*open[i].component, open[i].scope, net);
        // 2.b a network adds its components to the search, a base component is an instance
        const Open current = open[i];
        if (!current.component->binds.empty()) {
            aux_open_components(current, net, open);
        } else {
            out.push_back(aux_instance(*current.component, current.scope, net));
        }
    }
    // 3. the base components
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
