// priv_classify - the states, the inputs and the outputs of the components
//
// A state is a variable to which a flow gives a derivative or a transition a new value. An output
// is a variable that no component has as a state and that an equation y == g(x, u) of the invariant
// defines, or a state that another component reads. An input is any other variable that a flow, a
// reset or an output reads, or that the file declares as not controlled. Where a component uses its
// own output, the output is replaced by its value, in guards and the rest of the invariant too
// (CORA drops these conditions).
//
// Raises Error::converter_issue if two components give one variable a flow, or one jumps with a
// variable of another (parallel automata do not share states; their product may).
//
// Syntax:
//           components = priv_classify(instances, names);
//
// Inputs:
//           instances - the base components, or their product alone
//           names - the global variables
//
// Outputs:
//           components - the components with their variables sorted
//
// See also: priv_instantiate, priv_formalize

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesFlat.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesParallel.m
// CORA: converter/spaceex2cora/phase1/step5/applySymMapping.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::ExprView;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// States ------------------------------------------------------------------------------------------

/// The component that has each state.
using Owners = std::map<int, std::size_t>;

/// Gives the variable to component i; another component must not have it.
void aux_own(Owners &owners, int variable, std::size_t i, const std::vector<Instance> &instances,
             const Names &names, const Place &place) {
    const auto [at, is_new] = owners.emplace(variable, i);
    if (!is_new && at->second != i) {
        priv_fail(Error::converter_issue, place,
                  "the components '" + instances[at->second].name + "' and '" + instances[i].name +
                      "' both change the variable '" + names.names[std::size_t(variable)] +
                      "': convert with parallel = false");
    }
}

/// The states without a flow: the variables that jumps assign. They stand still between jumps.
void aux_own_jumping(Owners &owners, const std::vector<Instance> &instances, const Names &names) {
    for (std::size_t i = 0; i < instances.size(); ++i) {
        for (const Mode &mode : instances[i].modes) {
            for (const Jump &jump : mode.jumps) {
                for (const Assignment &a : jump.reset) {
                    if (!owners.contains(a.variable)) {
                        priv_warn(Warning::fallback, a.place,
                                  "the variable '" + names.names[std::size_t(a.variable)] +
                                      "' has no flow: its derivative is taken as 0");
                    }
                    aux_own(owners, a.variable, i, instances, names, a.place);
                }
            }
        }
    }
}

/// The states of a component that assigns nothing: the variables of its invariants.
void aux_own_invariants(Owners &owners, std::size_t i, const Instance &instance,
                        const Names &names) {
    for (const auto &[variable, owner] : owners) {
        if (owner == i) {
            return;
        }
    }
    for (const Mode &mode : instance.modes) {
        for (const Condition &c : mode.invariant) {
            for (const int v : priv_variables(c.f)) {
                if (c.bare < 0 && !owners.contains(v)) {
                    owners.emplace(v, i);
                    priv_warn(Warning::fallback, c.source.place,
                              "the component '" + instance.name + "' has no flow: '" +
                                  names.names[std::size_t(v)] +
                                  "' of its invariant is taken as a state that stands still");
                }
            }
        }
    }
}

/// The states of all components.
Owners aux_owners(const std::vector<Instance> &instances, const Names &names) {
    Owners owners;
    for (std::size_t i = 0; i < instances.size(); ++i) {
        for (const Mode &mode : instances[i].modes) {
            for (const Assignment &a : mode.flow) {
                aux_own(owners, a.variable, i, instances, names, a.place);
            }
        }
    }
    aux_own_jumping(owners, instances, names);
    for (std::size_t i = 0; i < instances.size(); ++i) {
        aux_own_invariants(owners, i, instances[i], names);
    }
    return owners;
}


// Outputs -----------------------------------------------------------------------------------------

/// The variables 0..n-1 as values, each itself.
std::vector<Expr> aux_identity(std::size_t n) {
    std::vector<Expr> values;
    values.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        values.push_back(Expr::var(int(i)));
    }
    return values;
}

/// The value of v from the equation f = 0; none if v does not stand in it with a constant factor.
std::optional<Expr> aux_solve(const Expr &f, int v, std::size_t n) {
    const ExprView top = f.view();
    if (top.op == ExprOp::sub) {
        const ExprView a = top.a.view(), b = top.b.view();
        if (a.op == ExprOp::var && a.index == v && !priv_variables(top.b).contains(v)) {
            return top.b;
        }
        if (b.op == ExprOp::var && b.index == v && !priv_variables(top.a).contains(v)) {
            return top.a;
        }
    }
    // f = a v + rest
    const std::optional<Affine> a = priv_affine(f.diff(v));
    if (!a || !a->a.empty() || a->c == 0.0) {
        return std::nullopt;
    }
    std::vector<Expr> without = aux_identity(n);
    without[std::size_t(v)] = Expr(0.0);
    return tensor::substitute(f, without) / Expr(-a->c);
}

/// The outputs that the invariant of a location defines, each with its value.
using Definitions = std::vector<std::pair<int, Expr>>;

/// Takes the equations out of the invariant that define a variable which `may_define` allows.
Definitions aux_definitions(std::vector<Condition> &invariant,
                            const std::function<bool(int)> &may_define, std::size_t n) {
    Definitions out;
    std::vector<Expr> values = aux_identity(n);
    std::vector<Condition> rest;
    for (const Condition &c : invariant) {
        const Expr f = tensor::substitute(c.f, values);
        // the variable alone on one side first, then any other
        std::vector<int> candidates;
        if (c.equality) {
            const std::set<int> variables = priv_variables(f);
            if (variables.contains(c.bare)) {
                candidates.push_back(c.bare);
            }
            candidates.insert(candidates.end(), variables.begin(), variables.end());
        }
        std::optional<std::pair<int, Expr>> found;
        for (const int v : candidates) {
            const std::optional<Expr> value = may_define(v) ? aux_solve(f, v, n) : std::nullopt;
            if (value) {
                found.emplace(v, *value);
                break;
            }
        }
        if (!found) {
            rest.push_back(c);
            continue;
        }
        // a value in the outputs known so far replaces the variable from here on
        values[std::size_t(found->first)] = found->second;
        out.push_back(*found);
    }
    // the values of the first outputs may hold later ones
    for (std::size_t k = out.size(); k-- > 0;) {
        out[k].second = tensor::substitute(out[k].second, values);
        values[std::size_t(out[k].first)] = out[k].second;
    }
    invariant = std::move(rest);
    return out;
}

/// Replaces the outputs of a location in all its formulas.
void aux_replace(Mode &mode, const Definitions &definitions, std::size_t n) {
    if (definitions.empty()) {
        return;
    }
    std::vector<Expr> values = aux_identity(n);
    for (const auto &[v, value] : definitions) {
        values[std::size_t(v)] = value;
    }
    const auto replace = [&](Expr &e) { e = tensor::substitute(e, values); };
    for (Assignment &a : mode.flow) {
        replace(a.value);
    }
    for (Condition &c : mode.invariant) {
        replace(c.f);
    }
    for (Jump &jump : mode.jumps) {
        for (Condition &c : jump.guard) {
            replace(c.f);
        }
        for (Assignment &a : jump.reset) {
            replace(a.value);
        }
    }
}


// Inputs ------------------------------------------------------------------------------------------

/// The variables that the flows, the resets and the outputs of a component read.
std::set<int> aux_read(const Instance &instance, const std::vector<Definitions> &definitions) {
    std::set<int> out;
    const auto add = [&](const Expr &e) { out.merge(priv_variables(e)); };
    for (const Mode &mode : instance.modes) {
        for (const Assignment &a : mode.flow) {
            add(a.value);
        }
        for (const Jump &jump : mode.jumps) {
            for (const Assignment &a : jump.reset) {
                add(a.value);
            }
        }
    }
    for (const Definitions &d : definitions) {
        for (const auto &[v, value] : d) {
            add(value);
        }
    }
    return out;
}

/// Those of the variables that fulfil the predicate, in their order.
std::vector<int> aux_filter(const std::vector<int> &variables,
                            const std::function<bool(int)> &holds) {
    std::vector<int> out;
    std::copy_if(variables.begin(), variables.end(), std::back_inserter(out), holds);
    return out;
}

/// The value of each output in a location: its definition, or the state itself.
std::vector<std::optional<Expr>> aux_output(const Component &c, const Definitions &definitions) {
    std::vector<std::optional<Expr>> out;
    for (const int v : c.outputs) {
        const auto d = std::find_if(definitions.begin(), definitions.end(),
                                    [&](const auto &entry) { return entry.first == v; });
        if (d != definitions.end()) {
            out.emplace_back(d->second);
        } else if (std::find(c.states.begin(), c.states.end(), v) != c.states.end()) {
            out.emplace_back(Expr::var(v));
        } else {
            out.emplace_back(std::nullopt);
        }
    }
    return out;
}


// Components --------------------------------------------------------------------------------------

/// Who has a variable: the states and the outputs of every component, and the outputs of each in
/// each of its locations.
struct Roles {
    Owners states, outputs;
    std::vector<std::vector<Definitions>> definitions;
    std::set<int> inputs; // of all components

    /// Whether the variable is a state of component i.
    bool is_state(int v, std::size_t i) const { return states.contains(v) && states.at(v) == i; }

    /// Whether an invariant of component i defines the variable.
    bool is_output(int v, std::size_t i) const { return outputs.contains(v) && outputs.at(v) == i; }
};

/// Takes the outputs of component i out of its invariants; the first component that defines a
/// variable has it.
void aux_take_outputs(std::size_t i, Instance &instance, std::size_t n, Roles &roles) {
    const auto may_define = [&](int v) {
        return !roles.states.contains(v) && (!roles.outputs.contains(v) || roles.is_output(v, i));
    };
    std::vector<Definitions> mine;
    for (Mode &mode : instance.modes) {
        mine.push_back(aux_definitions(mode.invariant, may_define, n));
        aux_replace(mode, mine.back(), n);
    }
    for (const Definitions &d : mine) {
        for (const auto &[v, value] : d) {
            roles.outputs.emplace(v, i);
        }
    }
    roles.definitions.push_back(std::move(mine));
}

/// The states of component i and its inputs: what is read or declared as one and no state of it.
Component aux_states_and_inputs(std::size_t i, const Instance &instance, Roles &roles) {
    const std::set<int> read = aux_read(instance, roles.definitions[i]);
    const auto is_input = [&](int v) {
        const bool declared = instance.declared_inputs.contains(v) && !roles.is_output(v, i);
        return !roles.is_state(v, i) && (read.contains(v) || declared);
    };
    Component c;
    c.states = aux_filter(instance.variables, [&](int v) { return roles.is_state(v, i); });
    c.inputs = aux_filter(instance.variables, is_input);
    roles.inputs.insert(c.inputs.begin(), c.inputs.end());
    return c;
}

/// Adds the outputs of component i: what its invariants define and its states that others read.
void aux_add_outputs(std::size_t i, const Instance &instance, const Roles &roles, Component &c) {
    c.outputs = aux_filter(instance.variables, [&](int v) {
        return roles.is_output(v, i) || (roles.is_state(v, i) && roles.inputs.contains(v));
    });
    for (const Definitions &d : roles.definitions[i]) {
        c.output.push_back(aux_output(c, d));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Component> priv_classify(std::vector<Instance> instances, const Names &names) {
    // 1. the states: what flows and jumps change
    Roles roles{aux_owners(instances, names), {}, {}, {}};
    // 2. the outputs that invariants define
    for (std::size_t i = 0; i < instances.size(); ++i) {
        aux_take_outputs(i, instances[i], names.names.size(), roles);
    }
    // 3. the components
    std::vector<Component> out(instances.size());
    // 4. their states and inputs
    for (std::size_t i = 0; i < instances.size(); ++i) {
        out[i] = aux_states_and_inputs(i, instances[i], roles);
    }
    // 5. the outputs, with the states that others read
    for (std::size_t i = 0; i < instances.size(); ++i) {
        aux_add_outputs(i, instances[i], roles, out[i]);
        out[i].automaton = std::move(instances[i]);
    }
    // 6. all sorted
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
