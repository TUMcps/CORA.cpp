// priv_config - the initial states, the forbidden states and the times of a SpaceEx cfg file
//
// A cfg file has lines key = value; a value in quotes may go over several lines, # starts a
// comment. Used are system, initially, forbidden, time-horizon and sampling-time. "initially" is
// one conjunction of bounds of single variables and of loc(component) == location; it must bound
// every state and every input of the system. Strict bounds are closed, and a condition on several
// variables is ignored with a warning, which leaves the set larger. Each alternative (|) of
// "forbidden" is an unsafe set in the locations that its loc(...) names, else in all.
//
// Raises Error::converter_issue with the file and the line for a line without '=', a missing
// quote, an unknown variable, component or location and a variable without bounds.
//
// Syntax:
//           config = priv_read_config(file);
//           priv_apply_config(config, components, names, model);
//
// Inputs:
//           file - the path of the cfg file
//           components - the components of the model
//           names - the global variables
//
// Outputs:
//           config - the entries as written
//           model - the model, its fields initial_set to sampling_time filled
//
// See also: spaceex2cora, priv_region

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl
// CORA: converter/spaceex2cora/phase3/parseSpaceExConfig.m
// CORA: converter/spaceex2cora/phase3/auxiliary/parseInitial.m
// CORA: converter/spaceex2cora/phase3/auxiliary/parseForbidden.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/spaceex/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using cora::sets::Interval;
using cora::specification::Specification;
using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The file ----------------------------------------------------------------------------------------

/// The text without white space at its ends.
std::string aux_trim(const std::string &text) {
    const std::size_t from = text.find_first_not_of(" \t\r\n");
    return from == std::string::npos
               ? std::string()
               : text.substr(from, text.find_last_not_of(" \t\r\n") - from + 1);
}

/// The lines of a text.
std::vector<std::string> aux_lines(const std::string &text) {
    std::vector<std::string> out(1);
    for (const char c : text) {
        if (c == '\n') {
            out.emplace_back();
        } else {
            out.back() += c;
        }
    }
    return out;
}

/// The value that starts in lines[i]; one in quotes may go on in the next lines, i follows.
Text aux_value(const std::vector<std::string> &lines, std::size_t &i, const std::string &start,
               const std::string &file) {
    const Place place{file, int(i) + 1};
    std::string text = aux_trim(start);
    if (text.empty() || text.front() != '"') {
        return {aux_trim(text.substr(0, text.find('#'))), place};
    }
    text.erase(0, 1);
    while (text.find('"') == std::string::npos) {
        if (++i >= lines.size()) {
            priv_fail(Error::converter_issue, place, "the quote of this value is not closed");
        }
        text += "\n" + lines[i];
    }
    return {text.substr(0, text.find('"')), place};
}

/// A line "key = value"; the value may go on in the next lines, i follows.
void aux_entry(const std::vector<std::string> &lines, std::size_t &i, const std::string &file,
               Config &out) {
    const std::string line = aux_trim(lines[i]);
    const std::size_t equal = line.find('=');
    if (equal == std::string::npos) {
        priv_fail(Error::converter_issue, {file, int(i) + 1},
                  "a line must be 'key = value', got '" + line + "'");
    }
    // kept if it is one that is used
    const std::pair<const char *, Text *> known[] = {{"system", &out.system},
                                                     {"initially", &out.initially},
                                                     {"forbidden", &out.forbidden},
                                                     {"time-horizon", &out.time_horizon},
                                                     {"sampling-time", &out.sampling_time}};
    const std::string key = aux_trim(line.substr(0, equal));
    const Text value = aux_value(lines, i, line.substr(equal + 1), file);
    for (const auto &[name, entry] : known) {
        if (key == name) {
            *entry = value;
        }
    }
}


// Names -------------------------------------------------------------------------------------------

/// The variable of a name in a cfg file: a global one, also written with the root in front.
int aux_variable(const std::string &name, const Names &names, const Component &component,
                 const Place &place) {
    int v = names.find(name);
    const std::string &path = component.automaton.parts.front();
    const std::string root = path.substr(0, path.find('.')) + ".";
    if (v < 0 && name.starts_with(root)) {
        v = names.find(name.substr(root.size()));
    }
    if (v < 0) {
        priv_fail(Error::converter_issue, place, "the model has no variable '" + name + "'");
    }
    return v;
}

/// The names of the variables as terms.
Lookup aux_lookup(const Names &names, const std::vector<Component> &components) {
    return [&](const std::string &name, const Place &place) {
        return Expr::var(aux_variable(name, names, components.front(), place));
    };
}

/// A base component of the model: the component that holds it and its position there.
struct Part {
    std::size_t component, part;
};

/// The base component that loc(name) means: by its path, by the end of the path, or the only one
/// for the empty name.
Part aux_part(const Relation &r, const std::vector<Component> &components) {
    std::vector<Part> found;
    for (std::size_t i = 0; i < components.size(); ++i) {
        const std::vector<std::string> &parts = components[i].automaton.parts;
        for (std::size_t k = 0; k < parts.size(); ++k) {
            const bool only = parts.size() == 1 && components.size() == 1 &&
                              (r.component.empty() || parts[k].starts_with(r.component + "."));
            if (only || parts[k] == r.component || parts[k].ends_with("." + r.component)) {
                found.push_back({i, k});
            }
        }
    }
    if (found.size() != 1) {
        priv_fail(Error::converter_issue, r.source.place,
                  "loc(" + r.component + ") names " +
                      (found.empty() ? "no component" : "several components") + " of the model");
    }
    return found.front();
}

/// The position of the location that loc(component) == location names in its base component.
int64_t aux_location(const Relation &r, const Part &part,
                     const std::vector<Component> &components) {
    const std::vector<std::string> &all =
        components[part.component].automaton.part_locations[part.part];
    const auto at = std::find(all.begin(), all.end(), r.location);
    if (at == all.end()) {
        priv_fail(Error::converter_issue, r.source.place,
                  "the component '" + components[part.component].automaton.parts[part.part] +
                      "' has no location '" + r.location + "'");
    }
    return at - all.begin();
}

/// The locations of a component whose base components are where `relations` put them.
std::vector<int64_t> aux_matching(std::size_t component, const Conjunction &relations,
                                  const std::vector<Component> &components) {
    std::vector<int64_t> out;
    const std::vector<Mode> &modes = components[component].automaton.modes;
    for (std::size_t l = 0; l < modes.size(); ++l) {
        const bool fits = std::all_of(relations.begin(), relations.end(), [&](const Relation &r) {
            const Part p = r.is_location ? aux_part(r, components) : Part{component + 1, 0};
            return p.component != component ||
                   modes[l].tuple[p.part] == aux_location(r, p, components);
        });
        if (fits) {
            out.push_back(int64_t(l));
        }
    }
    return out;
}


// The initial states ------------------------------------------------------------------------------

/// The bounds of every global variable; NaN where nothing bounds it.
struct Bounds {
    std::vector<double> lower, upper;
    std::vector<bool> known;
};

/// Intersects the bounds with a condition on one variable; one on several is ignored.
void aux_bound(const Relation &r, Bounds &bounds) {
    const Condition c = priv_condition(r);
    const std::optional<Affine> f = priv_affine(c.f);
    if (f && f->a.empty()) {
        if (c.equality ? f->c != 0.0 : f->c > 0.0) {
            priv_fail(Error::converter_issue, r.source.place,
                      "'" + r.source.text + "' holds nowhere: the initial set is empty");
        }
        return;
    }
    if (!f || f->a.size() > 1) {
        priv_warn(Warning::ignored_input, r.source.place,
                  "the initial set is an interval: the condition '" + r.source.text +
                      "' on several variables or on a nonlinear term is ignored");
        return;
    }
    // a x + c <= 0 bounds x by -c / a from above for a > 0, from below for a < 0
    const auto [v, a] = *f->a.begin();
    const auto i = std::size_t(v);
    const double at = f->c == 0.0 ? 0.0 : -f->c / a;
    bounds.known[i] = true;
    if (c.equality || a > 0.0) {
        bounds.upper[i] = std::min(bounds.upper[i], at);
    }
    if (c.equality || a < 0.0) {
        bounds.lower[i] = std::max(bounds.lower[i], at);
    }
}

/// The interval of the variables `wanted`; each needs a bound.
CORA_FROM_NUMBERS Interval aux_interval(const std::vector<std::string> &wanted, const Names &names,
                                        const Bounds &bounds, const Text &text) {
    std::vector<double> lower, upper;
    std::string missing;
    for (const std::string &name : wanted) {
        const auto v = std::size_t(names.find(name));
        missing += bounds.known[v] ? "" : (missing.empty() ? "'" : ", '") + name + "'";
        lower.push_back(bounds.lower[v]);
        upper.push_back(bounds.upper[v]);
        if (bounds.lower[v] > bounds.upper[v]) {
            priv_fail(Error::converter_issue, text.place,
                      "the bounds of '" + name + "' contradict each other");
        }
    }
    if (!missing.empty()) {
        priv_fail(Error::converter_issue, text.place,
                  "'initially' gives no bounds for " + missing +
                      ": every state and input needs "
                      "some");
    }
    const auto n = int64_t(wanted.size());
    return Interval(Tensor::from_data(lower, {n}), Tensor::from_data(upper, {n}));
}

/// The initial location of each component; empty if none is named. A component that is not named
/// starts in its first location.
std::vector<int64_t> aux_start(const Conjunction &relations,
                               const std::vector<Component> &components, const Text &text) {
    const auto is_location = [](const Relation &r) { return r.is_location; };
    std::vector<int64_t> out;
    if (std::none_of(relations.begin(), relations.end(), is_location)) {
        return out;
    }
    for (std::size_t i = 0; i < components.size(); ++i) {
        const std::vector<int64_t> all = aux_matching(i, relations, components);
        if (all.empty()) {
            priv_fail(Error::converter_issue, text.place,
                      "'initially' names two locations of one component");
        }
        if (all.size() > 1) {
            priv_warn(Warning::fallback, text.place,
                      "'initially' does not name the location of '" + components[i].automaton.name +
                          "': the first one that fits is taken");
        }
        out.push_back(all.front());
    }
    return out;
}

/// Puts the entry "initially" into the model.
void aux_initially(const Text &text, const std::vector<Component> &components, const Names &names,
                   SpaceExModel &model) {
    const std::vector<Conjunction> clauses =
        priv_parse_formula(text, aux_lookup(names, components));
    if (clauses.size() > 1) {
        priv_fail(Error::not_supported, text.place,
                  "'initially' has alternatives (|): one initial set is supported");
    }
    const double inf = std::numeric_limits<double>::infinity();
    const std::size_t n = names.names.size();
    Bounds bounds{std::vector<double>(n, -inf), std::vector<double>(n, inf),
                  std::vector<bool>(n, false)};
    for (const Relation &r : clauses.front()) {
        if (!r.is_location) {
            aux_bound(r, bounds);
        }
    }
    model.initial_set = aux_interval(model.states, names, bounds, text);
    if (!model.inputs.empty()) {
        model.input_set = aux_interval(model.inputs, names, bounds, text);
    }
    model.start_locations = aux_start(clauses.front(), components, text);
}


// The forbidden states ----------------------------------------------------------------------------

/// The locations of the system in which the relations on locations hold: those of the automaton,
/// or the location indices of a parallel one; empty if there is no such relation.
std::vector<int64_t> aux_active(const Conjunction &relations,
                                const std::vector<Component> &components, const Text &text) {
    const auto is_location = [](const Relation &r) { return r.is_location; };
    if (std::none_of(relations.begin(), relations.end(), is_location)) {
        return {};
    }
    // component 0 counts fastest, as in ParallelHybridAutomaton::location_index
    std::vector<int64_t> out = {0};
    int64_t stride = 1;
    for (std::size_t i = 0; i < components.size(); ++i) {
        const std::vector<int64_t> mine = aux_matching(i, relations, components);
        if (mine.size() * out.size() > 1000000) {
            priv_fail(Error::not_supported, text.place,
                      "'forbidden' names too many combinations of locations");
        }
        std::vector<int64_t> next;
        for (const int64_t l : mine) {
            for (const int64_t rest : out) {
                next.push_back(rest + l * stride);
            }
        }
        out = std::move(next);
        stride *= int64_t(components[i].automaton.modes.size());
    }
    if (out.empty()) {
        priv_fail(Error::converter_issue, text.place,
                  "'forbidden' names two locations of one component at once");
    }
    return out;
}

/// Puts the entry "forbidden" into the model: one unsafe set per alternative.
void aux_forbidden(const Text &text, const std::vector<Component> &components, const Names &names,
                   SpaceExModel &model) {
    // the dimension of every variable in the state of the whole system
    std::vector<int> index(names.names.size(), -1);
    for (std::size_t i = 0; i < model.states.size(); ++i) {
        index[std::size_t(names.find(model.states[i]))] = int(i);
    }
    const auto n = int64_t(model.states.size());
    for (const Conjunction &clause : priv_parse_formula(text, aux_lookup(names, components))) {
        std::vector<Condition> conditions;
        for (const Relation &r : clause) {
            if (r.is_location) {
                continue;
            }
            conditions.push_back(priv_condition(r));
            for (const int v : priv_variables(conditions.back().f)) {
                if (index[std::size_t(v)] < 0) {
                    priv_fail(Error::not_supported, r.source.place,
                              "'forbidden' has the condition '" + r.source.text + "' on '" +
                                  names.names[std::size_t(v)] + "', which is no state");
                }
            }
        }
        if (clause.empty()) {
            continue; // an empty entry forbids nothing
        }
        const Region unsafe = priv_region(conditions, index, n);
        const sets::Set set = std::visit([](const auto &S) { return sets::Set(S); }, unsafe);
        const std::vector<int64_t> active = aux_active(clause, components, text);
        model.specs.push_back({Specification::unsafe_set(set).with_locations(active), active});
    }
}

/// The number of an entry; none if the file has no such entry.
std::optional<double> aux_time(const Text &text, const std::string &key) {
    if (text.text.empty()) {
        return std::nullopt;
    }
    const Lookup none = [](const std::string &name, const Place &place) -> Expr {
        priv_fail(Error::converter_issue, place, "a number is expected, got '" + name + "'");
    };
    const std::optional<Affine> value = priv_affine(priv_parse_expression(text, none));
    if (!value || !value->a.empty() || !(value->c > 0.0)) {
        priv_fail(Error::converter_issue, text.place, "'" + key + "' must be a positive number");
    }
    return value->c;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Config priv_read_config(const std::string &file) {
    // 1. the lines of the file
    Config out;
    const std::vector<std::string> lines = aux_lines(priv_read_file(file));
    // 2. an entry each, but for empty lines and comments
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string line = aux_trim(lines[i]);
        if (!line.empty() && line.front() != '#') {
            aux_entry(lines, i, file, out);
        }
    }
    // 3. the entries
    return out;
}

void priv_apply_config(const Config &config, const std::vector<Component> &components,
                       const Names &names, SpaceExModel &model) {
    // 1. the initial states, the inputs and the locations
    if (!config.initially.text.empty()) {
        aux_initially(config.initially, components, names, model);
    }
    // 2. the forbidden states
    if (!config.forbidden.text.empty()) {
        aux_forbidden(config.forbidden, components, names, model);
    }
    // 3. the times
    model.t_final = aux_time(config.time_horizon, "time-horizon");
    model.sampling_time = aux_time(config.sampling_time, "sampling-time");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
