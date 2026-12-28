// priv_formalize - the system of the sorted components
//
// One location without transitions is a LinearSys, with its affine outputs, or a NonlinearSys; else
// one component is a HybridAutomaton, several a ParallelHybridAutomaton whose inputs are bound by
// their names. A flow or a reset is linear if every term is affine as written.
//
// Without an invariant a run may stay in the location, as in SpaceEx: the whole space. With
// urgent, as in CORA, the jumps happen: the invariant is the complement of the guards, where each
// is one inequality; a transition with a label waits for the others instead.
// Conditions on inputs are dropped: that enlarges invariants and guards, and forces no jump.
//
// Raises Error::converter_issue if a component reads an output that some location does not define.
//
// Syntax:
//           model = priv_formalize(components, names, name, urgent);
//
// Inputs:
//           components - the components, sorted by priv_classify
//           names - the global variables
//           name - the name of the model, any string
//           urgent - whether the jumps of a location without an invariant happen at once
//
// Outputs:
//           model - the system with its names, without the contents of a cfg file
//
// See also: priv_classify, priv_region

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Mark Wetzlinger
// CORA: converter/spaceex2cora/phase1/step5/FormalizeBaseComponent.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatrices.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m
// CORA: converter/spaceex2cora/phase2/StructHA2file.m
// CORA: converter/spaceex2cora/phase2/data2NonLinSys.m
// CORA: converter/spaceex2cora/phase2/data2ParallelHA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using cora::sets::Polytope;
using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Functions of the states and the inputs ----------------------------------------------------------

/// The spaces of a component: its n states, then its m inputs, and the place of every global
/// variable among them (-1: neither).
struct Space {
    int64_t n, m;
    std::vector<int> index;
    std::vector<Expr> values;

    /// Whether the variable is a state.
    bool is_state(int v) const {
        return index[std::size_t(v)] >= 0 && index[std::size_t(v)] < int(n);
    }
};

/// The spaces of a component.
Space aux_space(const Component &c, std::size_t variables) {
    Space s{int64_t(c.states.size()), int64_t(c.inputs.size()), std::vector<int>(variables, -1),
            std::vector<Expr>(variables, Expr(0.0))};
    int next = 0;
    for (const std::vector<int> *part : {&c.states, &c.inputs}) {
        for (const int v : *part) {
            s.index[std::size_t(v)] = next;
            s.values[std::size_t(v)] = Expr::var(next++);
        }
    }
    return s;
}

/// The matrices of f(x, u) = A x + B u + c.
struct Matrices {
    Tensor A, B, c;
    bool has_input = false, has_offset = false;
};

/// The matrices of functions of the global variables; none if one is not affine.
CORA_FROM_NUMBERS std::optional<Matrices> aux_matrices(const std::vector<Expr> &f, const Space &s) {
    const std::size_t p = f.size(), n = std::size_t(s.n), m = std::size_t(s.m);
    std::vector<double> A(p * n, 0.0), B(p * m, 0.0), c(p, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
        const std::optional<Affine> row = priv_affine(f[i]);
        if (!row) {
            return std::nullopt;
        }
        c[i] = row->c;
        for (const auto &[v, a] : row->a) {
            const auto j = std::size_t(s.index[std::size_t(v)]);
            (j < n ? A[i * n + j] : B[i * m + (j - n)]) = a;
        }
    }
    const auto nonzero = [](double x) { return x != 0.0; };
    const auto rows = int64_t(p);
    return Matrices{Tensor::from_data(A, {rows, s.n}), Tensor::from_data(B, {rows, s.m}),
                    Tensor::from_data(c, {rows}), std::any_of(B.begin(), B.end(), nonzero),
                    std::any_of(c.begin(), c.end(), nonzero)};
}

/// The functions on the states and the inputs of the component.
std::vector<Expr> aux_local(const std::vector<Expr> &f, const Space &s) {
    return tensor::substitute(f, s.values);
}

/// The nonlinear system x' = f(x, u).
NonlinearSys aux_nonlinear(const std::vector<Expr> &f, const Space &s) {
    const auto field = [&](std::vector<Expr> x, const std::vector<Expr> &u) {
        x.insert(x.end(), u.begin(), u.end());
        return tensor::substitute(f, x);
    };
    if (s.m == 0) {
        return NonlinearSys([&](const std::vector<Expr> &x) { return field(x, {}); }, s.n);
    }
    return NonlinearSys(field, s.n, s.m);
}


// Locations ---------------------------------------------------------------------------------------

/// The value that the assignments give each state: `otherwise` for one that none mentions.
std::vector<Expr> aux_assigned(const std::vector<Assignment> &assignments, const Component &c,
                               bool keep) {
    std::vector<Expr> f;
    for (const int v : c.states) {
        const auto a = std::find_if(assignments.begin(), assignments.end(),
                                    [&](const Assignment &x) { return x.variable == v; });
        f.push_back(a != assignments.end() ? a->value : (keep ? Expr::var(v) : Expr(0.0)));
    }
    return f;
}

/// The derivatives of a location; a state without one stands still.
std::vector<Expr> aux_flow(const Component &c, const Mode &mode, const Names &names) {
    std::string missing;
    for (const int v : c.states) {
        const bool has = std::any_of(mode.flow.begin(), mode.flow.end(),
                                     [&](const Assignment &a) { return a.variable == v; });
        missing += has ? "" : (missing.empty() ? "'" : ", '") + names.names[std::size_t(v)] + "'";
    }
    if (!missing.empty()) {
        priv_warn(Warning::fallback, mode.place,
                  "the location '" + mode.name + "' gives " + missing +
                      " no derivative: taken as 0");
    }
    return aux_assigned(mode.flow, c, false);
}

/// The conditions on the states alone. One on an input has no place in an automaton and is dropped
/// with a warning, which leaves the invariant or the guard larger.
std::vector<Condition> aux_on_states(const std::vector<Condition> &conditions, const Space &s,
                                     const char *what) {
    std::vector<Condition> out;
    std::string warned;
    for (const Condition &c : conditions) {
        const std::set<int> variables = priv_variables(c.f);
        if (std::all_of(variables.begin(), variables.end(), [&](int v) { return s.is_state(v); })) {
            out.push_back(c);
            continue;
        }
        // a chain a <= u <= b is two conditions of one text
        if (warned == c.source.text) {
            continue;
        }
        warned = c.source.text;
        priv_warn(Warning::ignored_input, c.source.place,
                  std::string(what) + " has the condition '" + c.source.text +
                      "' on a variable that is no state of the component; it is ignored (bounds of "
                      "an input belong into the input set, a variable of another component needs "
                      "parallel = false)");
    }
    return out;
}

/// How the jumps are read: whether beside other components, which a labelled jump waits for, and
/// whether those of a location without an invariant happen at once.
struct Jumps {
    bool parallel, urgent;
};

/// The invariant that makes the jumps of a location without one happen: the complement of the
/// guards of the jumps that wait for no other component; empty if they cover the space.
Region aux_urgent_invariant(const std::vector<std::vector<Condition>> &guards, const Mode &mode,
                            const Space &s, bool parallel) {
    std::vector<Condition> outside;
    for (std::size_t j = 0; j < guards.size(); ++j) {
        // a jump that waits for others, or whose guard lost a condition, need not happen
        const Jump &jump = mode.jumps[j];
        if ((parallel && !jump.label.empty()) || jump.guard.size() != guards[j].size()) {
            continue;
        }
        if (guards[j].empty()) {
            return Polytope::empty(s.n);
        }
        const Condition &g = guards[j].front();
        if (guards[j].size() > 1 || g.equality) {
            priv_warn(Warning::fallback, mode.jumps[j].place,
                      "the location '" + mode.name +
                          "' has no invariant and a guard of several conditions: a run may stay "
                          "although the guard holds; write the invariant into the model");
            continue;
        }
        const tensor::ExprView top = g.f.view();
        outside.push_back(
            {top.op == tensor::ExprOp::sub ? top.b - top.a : -g.f, false, !g.strict, -1, g.source});
    }
    // a <= 0 and -a <= 0, one of them strict, hold together nowhere
    for (std::size_t i = 0; i < outside.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const bool strict = outside[i].strict || outside[j].strict;
            const std::optional<Affine> sum = priv_affine(outside[i].f + outside[j].f);
            const bool apart = sum && sum->a.empty() && (sum->c > 0.0 || (strict && sum->c == 0.0));
            if (apart || (strict && priv_opposite(outside[i].f, outside[j].f))) {
                return Polytope::empty(s.n);
            }
        }
    }
    return priv_region(outside, s.index, s.n);
}

/// The reset of a jump.
Reset aux_reset(const Component &c, const Jump &jump, const Space &s) {
    const std::vector<Expr> f = aux_assigned(jump.reset, c, true);
    if (const std::optional<Matrices> M = aux_matrices(f, s)) {
        return LinearReset(M->A, s.m > 0 ? std::optional<Tensor>(M->B) : std::nullopt, M->c);
    }
    return NonlinearReset(aux_local(f, s), s.n, s.m);
}


// Jumps and outputs -------------------------------------------------------------------------------

/// The jumps of a location, their guards inside its invariant.
std::vector<Transition> aux_transitions(const Component &c, const Mode &mode, const Space &s,
                                        const std::vector<Condition> &invariant,
                                        const std::vector<std::vector<Condition>> &guards) {
    std::vector<Transition> out;
    for (std::size_t j = 0; j < guards.size(); ++j) {
        std::vector<Condition> both = guards[j];
        both.insert(both.end(), invariant.begin(), invariant.end());
        const Jump &jump = mode.jumps[j];
        out.emplace_back(priv_region(both, s.index, s.n), aux_reset(c, jump, s), jump.target,
                         jump.label);
    }
    return out;
}

/// The outputs of location l; an output that it does not define is refused if `read` by another
/// component, else 0.
std::vector<Expr> aux_outputs(const Component &c, std::size_t l, const Names &names,
                              const std::function<bool(int)> &read) {
    std::vector<Expr> out;
    for (std::size_t i = 0; i < c.outputs.size(); ++i) {
        if (c.output[l][i]) {
            out.push_back(*c.output[l][i]);
            continue;
        }
        const Mode &mode = c.automaton.modes[l];
        const std::string text = "the location '" + mode.name + "' of '" + c.automaton.name +
                                 "' does not define the output '" +
                                 names.names[std::size_t(c.outputs[i])] + "'";
        if (read(c.outputs[i])) {
            priv_fail(Error::converter_issue, mode.place, text + ", which another component reads");
        }
        priv_warn(Warning::fallback, mode.place, text + ": taken as 0");
        out.emplace_back(0.0);
    }
    return out;
}

/// x' = A x + B u + c with the affine outputs y = C x + D u + k, if there are any.
LinearSys aux_linear(const Matrices &F, const std::optional<Matrices> &Y, const Space &s) {
    const auto matrix = [&](bool used, const Tensor &M) {
        return used ? std::optional<Tensor>(M) : std::nullopt;
    };
    return LinearSys(F.A, matrix(s.m > 0, F.B), matrix(F.has_offset, F.c),
                     Y ? std::optional(Y->A) : std::nullopt,
                     Y ? matrix(Y->has_input, Y->B) : std::nullopt,
                     Y ? matrix(Y->has_offset, Y->c) : std::nullopt);
}

/// The location l of a component.
Location aux_location(const Component &c, std::size_t l, const Space &s, const Names &names,
                      Jumps how, const std::function<bool(int)> &read) {
    const Mode &mode = c.automaton.modes[l];
    // the invariant and the guards on the states
    const std::vector<Condition> invariant = aux_on_states(mode.invariant, s, "the invariant");
    std::vector<std::vector<Condition>> guards;
    guards.reserve(mode.jumps.size());
    for (const Jump &jump : mode.jumps) {
        guards.push_back(aux_on_states(jump.guard, s, "the guard"));
    }
    // no condition is the whole space; urgent jumps happen where the file has none
    if (!how.urgent && mode.invariant.empty() && !guards.empty()) {
        priv_warn(Warning::fallback, mode.place,
                  "the location '" + mode.name +
                      "' has no invariant: a run may stay although a guard holds, and a loop of "
                      "such jumps never ends; with urgent = true the jumps happen at once, as in "
                      "CORA");
    }
    Region region = how.urgent && mode.invariant.empty()
                        ? aux_urgent_invariant(guards, mode, s, how.parallel)
                        : priv_region(invariant, s.index, s.n);
    std::vector<Transition> jumps = aux_transitions(c, mode, s, invariant, guards);
    // the flow and the outputs, both linear or not
    const std::vector<Expr> f = aux_flow(c, mode, names), y = aux_outputs(c, l, names, read);
    const std::optional<Matrices> F = aux_matrices(f, s), Y = aux_matrices(y, s);
    if (!F) {
        const Location loc(mode.name, std::move(region), std::move(jumps),
                           aux_nonlinear(aux_local(f, s), s));
        return y.empty() ? loc : loc.with_output(aux_local(y, s));
    }
    const Location loc(mode.name, std::move(region), std::move(jumps),
                       aux_linear(*F, y.empty() ? std::nullopt : Y, s));
    // a linear flow holds outputs that are affine
    return y.empty() || Y ? loc : loc.with_output(aux_local(y, s));
}


// Systems -----------------------------------------------------------------------------------------

/// The names of the variables.
std::vector<std::string> aux_names(const std::vector<int> &variables, const Names &names) {
    std::vector<std::string> out;
    out.reserve(variables.size());
    for (const int v : variables) {
        out.push_back(names.names[std::size_t(v)]);
    }
    return out;
}

/// The names of the parts of a component.
SpaceExComponent aux_component_names(const Component &c, const Names &names) {
    SpaceExComponent out{c.automaton.name,
                         aux_names(c.states, names),
                         aux_names(c.inputs, names),
                         aux_names(c.outputs, names),
                         {}};
    for (const Mode &mode : c.automaton.modes) {
        out.locations.push_back(mode.name);
    }
    return out;
}

/// The model of a component with one location and no jumps: a continuous system.
SpaceExModel aux_continuous(const Component &c, const Names &names, const std::string &name) {
    const Space s = aux_space(c, names.names.size());
    const Mode &mode = c.automaton.modes.front();
    const std::vector<Expr> f = aux_flow(c, mode, names);
    const std::vector<Expr> y = aux_outputs(c, 0, names, [](int) { return false; });
    std::string warned;
    for (const Condition &condition : mode.invariant) {
        if (warned == condition.source.text) {
            continue; // the second half of a chain
        }
        warned = condition.source.text;
        priv_warn(Warning::ignored_input, condition.source.place,
                  "the condition '" + condition.source.text +
                      "' of the only location is ignored: a continuous system has no invariant");
    }
    // the linear system computes affine outputs; all of them stand beside the system too
    const std::optional<Matrices> F = aux_matrices(f, s), Y = aux_matrices(y, s);
    SpaceExModel out{.name = name,
                     .system = F ? SpaceExSystem(aux_linear(*F, y.empty() ? std::nullopt : Y, s))
                                 : SpaceExSystem(aux_nonlinear(aux_local(f, s), s))};
    out.output = aux_local(y, s);
    return out;
}

/// Whether the component is a LinearSys or a NonlinearSys: one location without jumps, and no note
/// that calls it an automaton.
bool aux_is_continuous(const Component &c) {
    const std::vector<Mode> &modes = c.automaton.modes;
    return modes.size() == 1 && modes.front().jumps.empty() && !c.automaton.hybrid;
}

/// The automaton of a component.
HybridAutomaton aux_automaton(const Component &c, const Names &names, Jumps how,
                              const std::function<bool(int)> &read, const std::string &name) {
    const Space s = aux_space(c, names.names.size());
    std::vector<Location> locations;
    locations.reserve(c.automaton.modes.size());
    for (std::size_t l = 0; l < c.automaton.modes.size(); ++l) {
        locations.push_back(aux_location(c, l, s, names, how, read));
    }
    return HybridAutomaton(name, std::move(locations));
}

/// The source of the input v of component i: the output of another component, or the global input
/// of its name, which `inputs` collects.
InputBind aux_input_bind(int v, std::size_t i, const std::vector<Component> &components,
                         std::vector<int> &inputs) {
    for (std::size_t k = 0; k < components.size(); ++k) {
        const std::vector<int> &outputs = components[k].outputs;
        const auto at = std::find(outputs.begin(), outputs.end(), v);
        if (k != i && at != outputs.end()) {
            return {int64_t(k), int64_t(at - outputs.begin())};
        }
    }
    const auto at = std::find(inputs.begin(), inputs.end(), v);
    const auto index = int64_t(at - inputs.begin());
    if (at == inputs.end()) {
        inputs.push_back(v);
    }
    return {-1, index};
}

/// The model of several components side by side.
SpaceExModel aux_parallel(const std::vector<Component> &components, const Names &names,
                          const std::string &name, bool urgent) {
    std::vector<HybridAutomaton> automata;
    std::vector<std::vector<InputBind>> binds;
    std::vector<int> states, inputs;
    for (std::size_t i = 0; i < components.size(); ++i) {
        // whether a component other than i has v as an input
        const auto read = [&](int v) {
            for (std::size_t k = 0; k < components.size(); ++k) {
                const std::vector<int> &in = components[k].inputs;
                if (k != i && std::find(in.begin(), in.end(), v) != in.end()) {
                    return true;
                }
            }
            return false;
        };
        const Component &c = components[i];
        automata.push_back(aux_automaton(c, names, {true, urgent}, read, c.automaton.name));
        states.insert(states.end(), c.states.begin(), c.states.end());
        // the inputs by their names
        std::vector<InputBind> &mine = binds.emplace_back();
        for (const int v : c.inputs) {
            mine.push_back(aux_input_bind(v, i, components, inputs));
        }
    }
    SpaceExModel out{.name = name,
                     .system =
                         ParallelHybridAutomaton(name, std::move(automata), std::move(binds))};
    out.states = aux_names(states, names);
    out.inputs = aux_names(inputs, names);
    return out;
}

/// The model of one component: a continuous system or a hybrid automaton.
SpaceExModel aux_single(const Component &c, const Names &names, const std::string &name,
                        bool urgent) {
    const auto unread = [](int) { return false; };
    SpaceExModel out =
        aux_is_continuous(c)
            ? aux_continuous(c, names, name)
            : SpaceExModel{.name = name,
                           .system = aux_automaton(c, names, {false, urgent}, unread, name)};
    out.states = aux_names(c.states, names);
    out.inputs = aux_names(c.inputs, names);
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpaceExModel priv_formalize(const std::vector<Component> &components, const Names &names,
                            const std::string &name, bool urgent) {
    // 1. the system of one component, or of several side by side
    SpaceExModel out = components.size() == 1 ? aux_single(components.front(), names, name, urgent)
                                              : aux_parallel(components, names, name, urgent);
    // 2. the names of the file
    for (const Component &c : components) {
        out.components.push_back(aux_component_names(c, names));
    }
    // 3. the model
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
