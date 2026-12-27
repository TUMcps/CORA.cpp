// cora2spaceex - a system as a SpaceEx model in an xml file
//
// A continuous system is a component with one location, a hybrid automaton a component with all
// its locations, a parallel hybrid automaton a network whose components share the names of the
// variables that bind them. Numbers are written with the digits that read back the same, so that
// spaceex2cora gives the system again; a guard then stands inside the invariant of its location.
//
// The outputs are written as equations y == g(x, u) in the invariants, resets with their inputs,
// labels as elements of their own; CORA drops the first two and writes the third as attributes,
// which its reader does not find. An invariant that is the whole space is written 0 <= 1 if jumps
// leave the location, since readers take a missing one as the complement of the guards. A note
// marks an automaton of one location without jumps, which else reads as a continuous system.
//
// Raises Error::not_supported for a location with a linear parametric flow and for a LinearSys with
// a disturbance E or a noise F; Error::config_file if the file cannot be written.
//
// Syntax:
//           cora2spaceex(system, xml_file);
//           cora2spaceex(model, xml_file);
//
// Inputs:
//           system - a LinearSys, NonlinearSys, HybridAutomaton or ParallelHybridAutomaton
//           model - a system with the names of its variables and components (where a name is no
//             name of SpaceEx or not unique, x1, u1, y1, ... are used) and its outputs
//           xml_file - the path of the file, any string; an existing file is replaced
//
// Outputs:
//           xml_file - the written file
//
// See also: spaceex2cora

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Farah Atour, Niklas Kochdumper
// CORA: converter/cora2spaceex/cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_assignment_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_flow_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_guard_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_headline_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_hybrid_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_invariant_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_levelSet_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_location_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_parameter_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_polytope_cora2spaceex.m
// CORA: converter/cora2spaceex/private/priv_transition_cora2spaceex.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <ios>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using cora::sets::CompOp;
using cora::sets::LevelSet;
using cora::sets::Polytope;
using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Terms -------------------------------------------------------------------------------------------

/// The names of the variables of a component: its states, its inputs, and its outputs.
struct Variables {
    std::vector<std::string> states, inputs, outputs;
};

/// The term with the names of the states and the inputs.
std::string aux_term(const Expr &e, const Variables &names) {
    const auto n = int(names.states.size());
    return e.to_string([&](int i) {
        return i < n ? names.states[std::size_t(i)] : names.inputs[std::size_t(i - n)];
    });
}

/// Row i of A x + B u + c as an expression, the zero terms left out.
Expr aux_row(const Tensor &A, const std::optional<Tensor> &B, const std::optional<Tensor> &c,
             int64_t i) {
    Expr out(0.0);
    int variable = 0;
    for (const Tensor *M : {&A, B ? &*B : nullptr}) {
        if (M == nullptr) {
            continue;
        }
        const std::vector<double> row = M->data();
        const int64_t cols = M->shape().back();
        for (int64_t j = 0; j < cols; ++j, ++variable) {
            const double w = row[std::size_t(i * cols + j)];
            const Expr x = Expr::var(variable);
            const Expr term = std::abs(w) == 1.0 ? x : Expr(std::abs(w)) * x;
            // a sign becomes the operator, but for the first term
            if (w != 0.0) {
                out = w > 0.0 ? out + term : (out.is_zero() ? -term : out - term);
            }
        }
    }
    const double offset = c ? c->data()[std::size_t(i)] : 0.0;
    return offset < 0.0 ? out - Expr(-offset) : out + Expr(offset);
}

/// A x + B u + c, one expression per row.
std::vector<Expr> aux_rows(const Tensor &A, const std::optional<Tensor> &B,
                           const std::optional<Tensor> &c) {
    std::vector<Expr> out;
    out.reserve(std::size_t(A.shape()[0]));
    for (int64_t i = 0; i < A.shape()[0]; ++i) {
        out.push_back(aux_row(A, B, c, i));
    }
    return out;
}

/// The derivatives of a flow with the offset c.
std::vector<Expr> aux_flow(const Flow &flow, const std::optional<Tensor> &c) {
    if (const auto *f = std::get_if<NonlinearSys>(&flow)) {
        return f->expressions();
    }
    if (std::holds_alternative<LinParamSys>(flow)) {
        CORA_FAIL(Error::not_supported,
                  "SpaceEx has no linear parametric flow; use one with fixed parameters");
    }
    const auto &sys = std::get<LinearSys>(flow);
    return aux_rows(sys.A(), sys.B(), c);
}

/// The outputs of a location; none if they are its states.
std::vector<Expr> aux_outputs(const Location &loc) {
    const auto *linear = std::get_if<LinearSys>(&loc.flow());
    if (!loc.output().empty() || linear == nullptr || !linear->C()) {
        return loc.output();
    }
    return aux_rows(*linear->C(), std::nullopt, std::nullopt);
}

/// The value of a reset for each state.
std::vector<Expr> aux_reset(const Reset &reset) {
    if (const auto *r = std::get_if<NonlinearReset>(&reset)) {
        return r->expressions();
    }
    const auto &r = std::get<LinearReset>(reset);
    return aux_rows(r.A(), r.B(), r.c());
}


// Formulas ----------------------------------------------------------------------------------------

/// The parts of a formula, joined by &.
std::string aux_and(const std::vector<std::string> &parts) {
    std::string out;
    for (const std::string &part : parts) {
        out += (out.empty() ? "" : " &\n") + part;
    }
    return out;
}

/// The equations name' == value, without those that keep a state if `skip_kept`.
std::string aux_assignments(const std::vector<Expr> &values, const Variables &names,
                            bool skip_kept) {
    std::vector<std::string> parts;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::string value = aux_term(values[i], names);
        if (!skip_kept || value != names.states[i]) {
            parts.push_back(names.states[i] + "' == " + value);
        }
    }
    return aux_and(parts);
}

/// The conditions of an invariant or a guard.
std::vector<std::string> aux_conditions(const Region &region, const Variables &names) {
    std::vector<std::string> out;
    // a level set f ~ 0
    if (const auto *L = std::get_if<LevelSet>(&region)) {
        for (std::size_t i = 0; i < L->equations().size(); ++i) {
            const CompOp op = L->comp_ops()[i];
            out.push_back(aux_term(L->equations()[i], names) +
                          (op == CompOp::eq ? " == 0" : (op == CompOp::lt ? " < 0" : " <= 0")));
        }
        return out;
    }
    // the rows A x <= b and Ae x == be
    const Polytope::Constraints rows = std::get<Polytope>(region).constraints();
    const auto add = [&](const Tensor &A, const Tensor &b, const char *op) {
        const std::vector<double> bound = b.data();
        for (std::size_t i = 0; i < bound.size(); ++i) {
            out.push_back(aux_term(aux_row(A, std::nullopt, std::nullopt, int64_t(i)), names) + op +
                          Expr(bound[i]).to_string({}));
        }
    };
    add(rows.A, rows.b, " <= ");
    add(rows.Ae, rows.be, " == ");
    return out;
}


// XML ---------------------------------------------------------------------------------------------

/// The text with the characters replaced that XML reserves.
std::string aux_escape(const std::string &text) {
    static const std::pair<char, const char *> reserved[] = {
        {'&', "&amp;"}, {'<', "&lt;"}, {'>', "&gt;"}, {'"', "&quot;"}};
    std::string out;
    for (const char c : text) {
        const auto *const at = std::find_if(std::begin(reserved), std::end(reserved),
                                            [&](const auto &r) { return r.first == c; });
        if (at != std::end(reserved)) {
            out += at->second;
        } else {
            out += c;
        }
    }
    return out;
}

/// An element with a text, nothing for an empty text.
std::string aux_element(const std::string &name, const std::string &text) {
    return text.empty() ? "" : "      <" + name + ">" + aux_escape(text) + "</" + name + ">\n";
}

/// The parameters of a component: its variables, of which it does not control the inputs, and its
/// labels.
std::string aux_parameters(const std::vector<std::string> &variables,
                           const std::vector<std::string> &inputs,
                           const std::set<std::string> &labels) {
    std::string out;
    for (const std::string &name : variables) {
        const bool input = std::find(inputs.begin(), inputs.end(), name) != inputs.end();
        out += "    <param name=\"" + aux_escape(name) +
               "\" type=\"real\" local=\"false\" d1=\"1\" d2=\"1\" dynamics=\"any\"" +
               (input ? " controlled=\"false\"" : "") + "/>\n";
    }
    for (const std::string &label : labels) {
        out += "    <param name=\"" + aux_escape(label) + "\" type=\"label\" local=\"false\"/>\n";
    }
    return out;
}

/// The labels of the transitions.
std::set<std::string> aux_labels(const std::vector<Location> &locations) {
    std::set<std::string> out;
    for (const Location &loc : locations) {
        for (const Transition &t : loc.transitions()) {
            if (!t.label().empty()) {
                out.insert(t.label());
            }
        }
    }
    return out;
}

/// The variables of a component, each once.
std::vector<std::string> aux_all(const Variables &names) {
    std::vector<std::string> out = names.states;
    for (const std::vector<std::string> *more : {&names.inputs, &names.outputs}) {
        for (const std::string &name : *more) {
            if (std::find(out.begin(), out.end(), name) == out.end()) {
                out.push_back(name);
            }
        }
    }
    return out;
}

/// A location with its flow, its invariant and the equations of its outputs.
std::string aux_location(const Location &loc, std::size_t id, const Variables &names) {
    std::vector<std::string> invariant = aux_conditions(loc.invariant(), names);
    if (invariant.empty() && !loc.transitions().empty()) {
        invariant.emplace_back("0 <= 1");
    }
    const std::vector<Expr> y = aux_outputs(loc);
    for (std::size_t i = 0; i < y.size(); ++i) {
        // an output that is a state has the name of the state
        const std::string value = aux_term(y[i], names);
        if (value != names.outputs[i]) {
            invariant.push_back(names.outputs[i] + " == " + value);
        }
    }
    return "    <location id=\"" + std::to_string(id + 1) + "\" name=\"" + aux_escape(loc.name()) +
           "\">\n" + aux_element("invariant", aux_and(invariant)) +
           aux_element("flow", aux_assignments(aux_flow(loc.flow(), loc.c()), names, false)) +
           "    </location>\n";
}

/// The transitions of a location.
std::string aux_transitions(const Location &loc, std::size_t id, const Variables &names) {
    std::string out;
    for (const Transition &t : loc.transitions()) {
        out += "    <transition source=\"" + std::to_string(id + 1) + "\" target=\"" +
               std::to_string(t.target() + 1) + "\">\n" + aux_element("label", t.label()) +
               aux_element("guard", aux_and(aux_conditions(t.guard(), names))) +
               aux_element("assignment", aux_assignments(aux_reset(t.reset()), names, true)) +
               "    </transition>\n";
    }
    return out;
}

/// A base component; `hybrid`: it is an automaton, whatever its size.
std::string aux_component(const std::string &id, const std::vector<Location> &locations,
                          const Variables &names, bool hybrid) {
    std::string out = "  <component id=\"" + aux_escape(id) + "\">\n" +
                      aux_parameters(aux_all(names), names.inputs, aux_labels(locations));
    for (std::size_t l = 0; l < locations.size(); ++l) {
        out += aux_location(locations[l], l, names);
    }
    // one location alone reads as a continuous system, unless a note says otherwise
    if (hybrid && locations.size() == 1 && locations.front().transitions().empty()) {
        out += "    <note>" + kHybridNote + "</note>\n";
    }
    for (std::size_t l = 0; l < locations.size(); ++l) {
        out += aux_transitions(locations[l], l, names);
    }
    return out + "  </component>\n";
}

/// A component of a network whose parameters are bound to the variables of the same names.
std::string aux_bind(const std::string &id, const std::vector<std::string> &names) {
    std::string out = "    <bind component=\"" + aux_escape(id + "_template") + "\" as=\"" +
                      aux_escape(id) + "\">\n";
    for (const std::string &name : names) {
        out += "      <map key=\"" + aux_escape(name) + "\">" + aux_escape(name) + "</map>\n";
    }
    return out + "    </bind>\n";
}


// Names -------------------------------------------------------------------------------------------

/// Whether a formula can hold the text as the name of a variable.
bool aux_is_name(const std::string &text) {
    static const std::set<std::string> words = {
        "sin",  "cos",  "tan",  "exp",   "sqrt",  "log",   "ln",  "log10", "asin", "acos", "atan",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "pow", "loc",   "true", "false"};
    const auto inside = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.';
    };
    return !text.empty() && std::isdigit(static_cast<unsigned char>(text.front())) == 0 &&
           text.front() != '.' && std::all_of(text.begin(), text.end(), inside) &&
           !words.contains(text);
}

/// The names of the `n` variables of one kind: those given if there are n, all names and unused so
/// far, else prefix1, prefix2, ...
std::vector<std::string> aux_choose(const std::vector<std::string> &given, std::size_t n,
                                    const std::string &prefix, std::set<std::string> &used) {
    std::set<std::string> now = used;
    const bool good =
        given.size() == n && std::all_of(given.begin(), given.end(), [&](const auto &s) {
            return aux_is_name(s) && now.insert(s).second;
        });
    std::vector<std::string> out = given;
    if (!good) {
        out.clear();
        for (std::size_t i = 1; out.size() < n; ++i) {
            const std::string name = prefix + std::to_string(i);
            if (!used.contains(name)) {
                out.push_back(name);
            }
        }
    }
    used.insert(out.begin(), out.end());
    return out;
}

/// The end of a path "system.ball" with its dots replaced, or `otherwise` without one.
std::string aux_id(const std::string &path, const std::string &otherwise) {
    const std::size_t dot = path.find('.');
    std::string out = dot == std::string::npos ? path : path.substr(dot + 1);
    std::replace(out.begin(), out.end(), '.', '_');
    return out.empty() ? otherwise : out;
}


// Systems -----------------------------------------------------------------------------------------

/// The locations of a component of its own: those of an automaton, or one for a flow.
std::vector<Location> aux_locations(const SpaceExModel &model) {
    if (const auto *HA = std::get_if<HybridAutomaton>(&model.system)) {
        return HA->locations();
    }
    const auto one = [&](const Location &loc) {
        return std::vector<Location>{model.output.empty() ? loc : loc.with_output(model.output)};
    };
    if (const auto *f = std::get_if<NonlinearSys>(&model.system)) {
        return one(Location("always", Polytope::inf(f->dim()), {}, *f));
    }
    const auto &sys = std::get<LinearSys>(model.system);
    if (!priv_zero_term(sys.E()) || !priv_zero_term(sys.F())) {
        CORA_FAIL(Error::not_supported,
                  "a file has no disturbance (E) and no noise (F); make them inputs, with the "
                  "matrices [B E] and [D F]");
    }
    return one(Location("always", Polytope::inf(sys.dim()), {}, sys));
}

/// The number of inputs of locations: the most that one has.
std::size_t aux_inputs(const std::vector<Location> &locations) {
    int64_t m = 0;
    for (const Location &loc : locations) {
        m = std::max(m, loc.input_dim());
    }
    return std::size_t(m);
}

/// The components of a system that is no network.
std::string aux_single(const SpaceExModel &model) {
    const std::vector<Location> locations = aux_locations(model);
    const SpaceExComponent given =
        model.components.size() == 1 ? model.components.front() : SpaceExComponent{};
    std::set<std::string> used;
    Variables names;
    names.states = aux_choose(given.states, std::size_t(locations.front().dim()), "x", used);
    names.inputs = aux_choose(given.inputs, aux_inputs(locations), "u", used);
    names.outputs = aux_choose(given.outputs, aux_outputs(locations.front()).size(), "y", used);
    const bool hybrid = std::holds_alternative<HybridAutomaton>(model.system);
    return aux_component(aux_id(given.name, "model"), locations, names, hybrid);
}

/// The state that output i of a component is in every location, or -1.
int aux_output_state(const std::vector<Location> &locations, std::size_t i) {
    int state = -2;
    for (const Location &loc : locations) {
        const std::vector<Expr> y = aux_outputs(loc);
        const tensor::ExprView v = (y.empty() ? Expr::var(int(i)) : y[i]).view();
        const int here = v.op == tensor::ExprOp::var && v.index < int(loc.dim()) ? v.index : -1;
        state = state == -2 || state == here ? here : -1;
    }
    return state;
}

/// The variables of the components of a parallel automaton: its joint states and global inputs `u`,
/// and an output by its name in the model, else by the name of its state if it is one.
std::vector<Variables> aux_network_names(const ParallelHybridAutomaton &PHA,
                                         const SpaceExModel &model, std::vector<std::string> &u) {
    const std::vector<HybridAutomaton> &all = PHA.components();
    std::set<std::string> used;
    const std::vector<std::string> x = aux_choose(model.states, std::size_t(PHA.dim()), "x", used);
    u = aux_choose(model.inputs, std::size_t(PHA.input_dim()), "u", used);
    std::vector<Variables> out(all.size());
    for (std::size_t k = 0; k < all.size(); ++k) {
        for (const int64_t s : PHA.state_binds()[k]) {
            out[k].states.push_back(x[std::size_t(s)]);
        }
        // the outputs that are no states get a name of their own
        const std::vector<Expr> y = aux_outputs(all[k].locations().front());
        const std::size_t p = y.empty() ? std::size_t(all[k].dim()) : y.size();
        const bool named =
            model.components.size() == all.size() && model.components[k].outputs.size() == p;
        for (std::size_t i = 0; i < p; ++i) {
            const int state = aux_output_state(all[k].locations(), i);
            const std::string own = state >= 0 ? out[k].states[std::size_t(state)] : "";
            const std::vector<std::string> given =
                named ? std::vector<std::string>{model.components[k].outputs[i]}
                      : std::vector<std::string>{};
            const bool as_state = !own.empty() && (!named || given.front() == own);
            out[k].outputs.push_back(as_state ? own : aux_choose(given, 1, "y", used).front());
        }
    }
    // an input has the name of what it is bound to
    for (std::size_t k = 0; k < all.size(); ++k) {
        for (const InputBind &b : PHA.input_binds()[k]) {
            out[k].inputs.push_back(
                b.is_global() ? u[std::size_t(b.index)]
                              : out[std::size_t(b.component)].outputs[std::size_t(b.index)]);
        }
    }
    return out;
}

/// The components of a parallel hybrid automaton and the network that binds them.
std::string aux_network(const ParallelHybridAutomaton &PHA, const SpaceExModel &model) {
    const std::vector<HybridAutomaton> &all = PHA.components();
    std::vector<std::string> model_inputs;
    const std::vector<Variables> names = aux_network_names(PHA, model, model_inputs);
    std::string components, binds, root = "system";
    std::vector<std::string> variables;
    std::set<std::string> labels, ids;
    for (std::size_t k = 0; k < all.size(); ++k) {
        const std::string path =
            model.components.size() == all.size() ? model.components[k].name : "";
        if (path.find('.') != std::string::npos) {
            root = path.substr(0, path.find('.'));
        }
        // an id of its own for each component
        std::string id = aux_id(path, "comp" + std::to_string(k + 1));
        id += ids.insert(id).second ? "" : "_" + std::to_string(k + 1);
        components += aux_component(id + "_template", all[k].locations(), names[k], false);
        const std::vector<std::string> mine = aux_all(names[k]);
        const std::set<std::string> jumps = aux_labels(all[k].locations());
        std::vector<std::string> bound = mine;
        bound.insert(bound.end(), jumps.begin(), jumps.end());
        binds += aux_bind(id, bound);
        // the network has every variable and label once
        for (const std::string &name : mine) {
            if (std::find(variables.begin(), variables.end(), name) == variables.end()) {
                variables.push_back(name);
            }
        }
        labels.insert(jumps.begin(), jumps.end());
    }
    return components + "  <component id=\"" + aux_escape(root) + "\">\n" +
           aux_parameters(variables, model_inputs, labels) + binds + "  </component>\n";
}

} // namespace


// ===========================================  MAIN  =========================================== //

void cora2spaceex(const SpaceExSystem &system, const std::string &xml_file) {
    // check inputs
    InputChecks checks;

    // 1. the system without names
    cora2spaceex(SpaceExModel{.name = "model", .system = system}, xml_file);
}

void cora2spaceex(const SpaceExModel &model, const std::string &xml_file) {
    // check inputs
    InputChecks checks;

    // 1. the components: a network, or one alone
    const auto *PHA = std::get_if<ParallelHybridAutomaton>(&model.system);
    const std::string components = PHA != nullptr ? aux_network(*PHA, model) : aux_single(model);
    // 2. the file around them
    std::ofstream out(xml_file, std::ios::binary);
    out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           "<sspaceex xmlns=\"http://www-verimag.imag.fr/xml-namespaces/sspaceex\" version=\"0.2\" "
           "math=\"SpaceEx\">\n"
        << components << "</sspaceex>\n";
    out.close();
    // 3. a file that cannot be written is an error
    if (!out) {
        CORA_FAIL(Error::config_file, "cannot write the file '" + xml_file + "'");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
