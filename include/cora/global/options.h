// options - the field lists of option structs, with what each option allows and means
//
// A problem or an algorithm is a plain struct of options with defaults. Its static fields() lists
// every member once, by name, so the Python bindings build the struct from keyword arguments, and
// an unknown keyword is refused with the closest name. A field can carry an Option, which holds
// the description and the limits of its value: the check is part of the field, validate_options
// runs it, and Python reads the same limits and descriptions. A common option (time_step, ...) is
// one Option defined once; an algorithm lists the ones it uses, as is or with a detail changed. An
// option may be bounded by a field of the problem, and the rules across options match its kind.
//
// Syntax:
//           static constexpr auto fields() { return std::make_tuple(field("time_step",
//             &S::time_step, options::time_step), field("damping", &S::damping,
//             options::range(0.0, 1.0))); }
//           options::time_step.but({.min = 0.5})
//           validate_options(alg);
//           validate_options(alg, problem);
//           options::one_of({{"half", "halfspaces"}, {"gen", "generators"}})
//           std::vector<OptionInfo> infos = describe_fields<S>();
//           std::string hint = did_you_mean("time_stp", {"time_step", "t_final"});
//
// See also: dynamics/dynamics/cont_dynamics.h, dynamics/dynamics/algorithms/common_options.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA checks its structs at run time against a table (validateOptions).

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cora::option {
// The option -------------------------------------------------------------------------------------

/// A choice of a string option with what it means: {"half", "halfspaces"}.
struct Described {
    /// The string.
    const char *name = nullptr;
    /// What it means.
    const char *doc = nullptr;
};

/// The most choices with descriptions an option has.
inline constexpr std::size_t max_described = 8;

/// What an option allows and means: the description and the limits of its value. A member that is
/// not mentioned is unset, so `but` tells it from one set to its default: {.min_open = false}
/// allows the least value itself, {} keeps the limit.
struct Option {
    /// What the option means, once for every algorithm that uses it; none: not mentioned.
    const char *doc = nullptr;
    /// The least value, if any.
    std::optional<double> min{};
    /// The largest value, if any.
    std::optional<double> max{};
    /// Whether min itself is refused; unset: it is allowed.
    std::optional<bool> min_open{};
    /// Whether max itself is refused; unset: it is allowed.
    std::optional<bool> max_open{};
    /// Whether an infinite or NaN value is refused (a floating-point option); unset: it is allowed.
    std::optional<bool> finite{};
    /// The fewest entries of a list; unset: any number.
    std::optional<std::size_t> min_size{};
    /// The exact number of entries of a list, if any.
    std::optional<std::size_t> size{};
    /// The value of the example of the message, `{.name = example}`; none: no example.
    const char *example = nullptr;
    /// The admissible strings of a string option, separated by '|'; none: any string.
    const char *choices = nullptr;
    /// The admissible strings with their descriptions (one_of({{"gen", "..."}})); empty: none.
    std::array<Described, max_described> described{};
    /// What the option is, the same for every algorithm that uses it (a common option): the rules
    /// across options match it, never the name of a field.
    const char *kind = nullptr;
    /// The field of the problem the value may not exceed ("t_final"); none: no bound.
    const char *at_most_problem = nullptr;

    /// The same option with the members of `c` that are set changed, the rest kept.
    constexpr Option but(const Option &c) const {
        Option o = *this;
        o.doc = c.doc != nullptr ? c.doc : doc;
        o.min = c.min ? c.min : min;
        o.max = c.max ? c.max : max;
        o.min_open = c.min_open ? c.min_open : min_open;
        o.max_open = c.max_open ? c.max_open : max_open;
        o.finite = c.finite ? c.finite : finite;
        o.min_size = c.min_size ? c.min_size : min_size;
        o.size = c.size ? c.size : size;
        o.example = c.example != nullptr ? c.example : example;
        o.choices = c.choices != nullptr ? c.choices : choices;
        o.described = c.described[0].name != nullptr ? c.described : described;
        o.kind = c.kind != nullptr ? c.kind : kind;
        o.at_most_problem = c.at_most_problem != nullptr ? c.at_most_problem : at_most_problem;
        return o;
    }

    /// The description, "" if there is none.
    constexpr const char *description() const { return doc != nullptr ? doc : ""; }
    /// Whether min itself is refused.
    constexpr bool is_min_open() const { return min_open.value_or(false); }
    /// Whether max itself is refused.
    constexpr bool is_max_open() const { return max_open.value_or(false); }
    /// Whether an infinite or NaN value is refused.
    constexpr bool is_finite() const { return finite.value_or(false); }
    /// The fewest entries of a list, 0 if any number is allowed.
    constexpr std::size_t least_entries() const { return min_size.value_or(0); }
};

/// The type of one value of an option whose member is a T: itself, or what a std::vector holds.
template <class T>
struct ElementOf {
    /// The type of one value.
    using type = T;
};

/// The element of a std::vector.
template <class U, class A>
struct ElementOf<std::vector<U, A>> {
    /// The type of one entry.
    using type = U;
};

/// The type of one value of an option whose member is a T.
template <class T>
using element_t = typename ElementOf<T>::type;


// The builders ------------------------------------------------------------------------------------

/// A value of at least `least`.
constexpr Option at_least(double least) { return Option{.min = least}; }

/// A value above 0, and finite if it is a floating-point number.
constexpr Option positive() { return Option{.min = 0, .min_open = true, .finite = true}; }

/// A value of at least 0, and finite if it is a floating-point number.
constexpr Option nonnegative() { return Option{.min = 0, .finite = true}; }

/// A value of at most `most`.
constexpr Option at_most(double most) { return Option{.max = most}; }

/// A value from `least` to `most`, both allowed.
constexpr Option range(double least, double most) { return Option{.min = least, .max = most}; }

/// A value from `least` to `most`, neither allowed.
constexpr Option open_range(double least, double most) {
    return Option{.min = least, .max = most, .min_open = true, .max_open = true};
}

/// One of the strings of `names` (separated by '|'; an empty one between two bars is allowed).
constexpr Option one_of(const char *names) { return Option{.choices = names}; }

/// One of the strings of `list`, each with what it means: one_of({{"gen", "generators"}, ...}).
template <std::size_t N>
constexpr Option one_of(const Described (&list)[N]) {
    static_assert(N <= max_described, "one_of: at most max_described choices");
    Option o;
    for (std::size_t k = 0; k < N; ++k) {
        o.described[k] = list[k];
    }
    return o;
}

/// A list of at least `count` entries.
constexpr Option at_least_entries(std::size_t count) { return Option{.min_size = count}; }

/// A list of exactly `count` entries.
constexpr Option entries(std::size_t count) { return Option{.size = count}; }


// The checks --------------------------------------------------------------------------------------

/// The number as the messages show it, 0.5, 1e-10, 3.
std::string show_number(double value);

/// Raises Error::wrong_value for the option `name` of the struct `label`: "label: name what";
/// `limits.example` adds the call that would work, written with `call` (the label if empty).
[[noreturn]] void refuse(const std::string &label, const std::string &name, const std::string &what,
                         const Option &limits, const std::string &call = "");

/// "" if `value` is allowed by `limits`, else what is wrong, "must be positive and finite, got 0".
std::string violation_of_number(const Option &limits, double value, bool integral,
                                const std::string &shown);

/// "" if `count` entries are allowed by `limits`, else what is wrong.
std::string violation_of_size(const Option &limits, std::size_t count);

/// "" if `value` is one of the choices of `limits` (or there are none), else what is wrong, with
/// the choices, their descriptions and the closest one.
std::string violation_of_choice(const Option &limits, const std::string &value);

/// The choices of a string option with their descriptions ("" where there is none); empty if any
/// string is allowed.
std::vector<std::pair<std::string, std::string>> choices_of(const Option &limits);

/// "" if `value` is at most `bound`, the field `bound_name` of the problem, else the message after
/// the label: "time_step must be positive and at most t_final (1.2), got 2.\n  Use ...".
std::string violation_of_problem(const std::string &name, const Option &limits, double value,
                                 bool integral, const std::string &bound_name, double bound);

/// The limits in words, "positive and finite", "2 or 3", "in (0, 1)"; "" if the value is free.
std::string requirement_of(const Option &limits, bool integral);

/// Checks one value (or each entry of a list) against its option; raises if one is refused.
template <class V>
void check_value(const std::string &label, const std::string &name, const Option &limits,
                 const V &value, const std::string &call = "") {
    if constexpr (requires {
                      value.size();
                      value.begin();
                  } && !std::is_same_v<V, std::string>) {
        const std::string wrong = violation_of_size(limits, value.size());
        if (!wrong.empty()) {
            refuse(label, name, wrong, limits, call);
        }
        for (const auto &entry : value) {
            check_value(label, name, limits, entry, call);
        }
    } else if constexpr (std::is_same_v<V, bool>) {
        // a flag has no limits
    } else if constexpr (std::is_arithmetic_v<V>) {
        const std::string shown =
            std::is_integral_v<V> ? std::to_string(value) : show_number(static_cast<double>(value));
        const std::string wrong =
            violation_of_number(limits, static_cast<double>(value), std::is_integral_v<V>, shown);
        if (!wrong.empty()) {
            refuse(label, name, wrong, limits, call);
        }
    } else if constexpr (std::is_same_v<V, std::string>) {
        const std::string wrong = violation_of_choice(limits, value);
        if (!wrong.empty()) {
            refuse(label, name, wrong, limits, call);
        }
    }
}

/// Raises Error::wrong_value with the message as it is.
[[noreturn]] void fail_option(const std::string &message);


// The rules across options ------------------------------------------------------------------------

/// The condition of a rule: the option of the kind has the value (options::tensor_order == 3).
struct Condition {
    /// The kind of the option.
    const char *kind = nullptr;
    /// The value that makes the rule apply.
    double value = 0;
};

/// The condition that the common option `option` has `value`.
constexpr Condition operator==(const Option &option, double value) { return {option.kind, value}; }

/// The most options a rule needs.
inline constexpr std::size_t max_needed = 4;

/// A rule across options: when the condition holds, the options it needs must be set (above 0).
/// It applies to an algorithm that has all of them, matched by their kind.
struct Rule {
    /// When the rule applies.
    Condition when;
    /// The options needed then, with the examples of the message.
    std::array<Described, max_needed> needs{};
    /// The value of the condition's option that needs none of them, if one is said.
    std::optional<double> instead{};
};

/// The rule that `when` needs the options of `needs`; `instead` is the value that needs none.
constexpr Rule requires_when(Condition when, std::initializer_list<Option> needs,
                             std::optional<double> instead = std::nullopt) {
    Rule rule{when, {}, instead};
    std::size_t k = 0;
    for (const Option &o : needs) {
        rule.needs[k++] = {o.kind, o.example};
    }
    return rule;
}

/// One value of an algorithm for the rules: its kind, the name of its field and the value.
struct Given {
    /// The kind of the common option.
    std::string kind;
    /// The name of the field.
    std::string name;
    /// The value.
    double value = 0;
};

/// The rules across the common options (common_options.h).
std::vector<Rule> cross_option_rules();

/// Refuses the values that break a rule whose options are all among `given`: "label: tensor_order=3
/// needs error_order and intermediate_order.\n  Set both, e.g. ..., or use tensor_order=2."
void check_rules(const std::string &label, const std::vector<Given> &given);

} // namespace cora::option

namespace cora {
// The fields --------------------------------------------------------------------------------------

/// One member of an option struct: its name, where it is, and what it allows.
template <class S, class T>
struct Field {
    /// The name of the field, as Python's keyword.
    const char *name;
    /// The member of the options struct that holds the field.
    T S::*member;
    /// The check and the description of the field; none by default.
    option::Option option{};
};

/// The field `name` of `member`, with the check and the description of `option`.
template <class S, class T>
constexpr Field<S, T> field(const char *name, T S::*member, option::Option option = {}) {
    return {name, member, option};
}

/// The names of the fields of S.
template <class S>
std::vector<std::string> field_names() {
    std::vector<std::string> names;
    std::apply([&](const auto &...f) { (names.push_back(f.name), ...); }, S::fields());
    return names;
}


// The description ---------------------------------------------------------------------------------

/// What an option is, for Python and the documentation: read from the field and the default.
struct OptionInfo {
    /// The name of the option, the keyword.
    std::string name;
    /// Its type: "int", "float", "bool", "str", "list[...]" or "object".
    std::string type;
    /// What it means (the common description, if the option is one).
    std::string doc;
    /// What it allows in words, "positive and finite"; "" if anything.
    std::string requirement;
    /// The limits of its value (of each entry of a list), as the check applies them.
    option::Option limits;
    /// Its default, as text; "" if it has none that has a text.
    std::string default_value;
};

namespace detail {

/// The name of the type of an option, as Python spells it.
template <class T>
std::string type_name() {
    if constexpr (std::is_same_v<T, bool>) {
        return "bool";
    } else if constexpr (std::is_integral_v<T>) {
        return "int";
    } else if constexpr (std::is_floating_point_v<T>) {
        return "float";
    } else if constexpr (std::is_same_v<T, std::string>) {
        return "str";
    } else if constexpr (std::is_enum_v<T>) {
        return "enum";
    } else if constexpr (std::is_same_v<T, option::element_t<T>>) {
        return "object";
    } else {
        return "list[" + type_name<option::element_t<T>>() + "]";
    }
}

/// A default value as text, "" if it has none.
template <class T>
std::string default_text(const T &value) {
    if constexpr (std::is_same_v<T, bool>) {
        return value ? "true" : "false";
    } else if constexpr (std::is_arithmetic_v<T>) {
        return option::show_number(static_cast<double>(value));
    } else if constexpr (std::is_same_v<T, std::string>) {
        return "\"" + value + "\"";
    } else if constexpr (std::is_same_v<T, std::vector<option::element_t<T>>> &&
                         !std::is_same_v<T, option::element_t<T>>) {
        std::string text;
        for (const auto &entry : value) {
            text += (text.empty() ? "" : ", ") + default_text(entry);
        }
        return "[" + text + "]";
    } else {
        return "";
    }
}

/// How the examples of the messages of S write it: its call constant if it has one, else its label.
template <class S>
std::string call_of() {
    if constexpr (requires { S::call; }) {
        return S::call;
    } else {
        return "";
    }
}

/// What the messages of S call it: its type name where it has one, else its algorithm name.
template <class S>
std::string label_of() {
    if constexpr (requires { S::type; }) {
        return S::type;
    } else if constexpr (requires { S::name; }) {
        return S::name;
    } else {
        return "";
    }
}

/// A struct with fields(): a problem whose fields an option may be bounded by.
template <class P>
concept HasFields = requires { P::fields(); };

/// The values of the fields of `s` that are common options (a kind) and numbers, for the rules.
template <class S>
std::vector<option::Given> given_of(const S &s) {
    std::vector<option::Given> out;
    std::apply(
        [&](const auto &...f) {
            (([&] {
                 using V = std::decay_t<decltype(s.*(f.member))>;
                 if constexpr (std::is_arithmetic_v<V> && !std::is_same_v<V, bool>) {
                     if (f.option.kind != nullptr) {
                         out.push_back({f.option.kind, f.name, static_cast<double>(s.*(f.member))});
                     }
                 }
             }()),
             ...);
        },
        S::fields());
    return out;
}

/// The value of the field `name` of the problem p, if it is a number.
template <class P>
std::optional<double> problem_value(const P &p, const std::string &name) {
    std::optional<double> out;
    std::apply(
        [&](const auto &...g) {
            (([&] {
                 using V = std::decay_t<decltype(p.*(g.member))>;
                 if constexpr (std::is_arithmetic_v<V> && !std::is_same_v<V, bool>) {
                     if (name == g.name) {
                         out = static_cast<double>(p.*(g.member));
                     }
                 }
             }()),
             ...);
        },
        P::fields());
    return out;
}

/// Refuses a value of `s` above the field of the problem its option names (at_most_problem).
template <class S, class P>
void check_problem_relations(const std::string &label, const S &s, const P &problem) {
    std::apply(
        [&](const auto &...f) {
            (([&] {
                 using V = std::decay_t<decltype(s.*(f.member))>;
                 if constexpr (std::is_arithmetic_v<V> && !std::is_same_v<V, bool>) {
                     const char *bound = f.option.at_most_problem;
                     const std::optional<double> b =
                         bound != nullptr ? problem_value(problem, bound) : std::nullopt;
                     const std::string wrong =
                         b ? option::violation_of_problem(f.name, f.option,
                                                          static_cast<double>(s.*(f.member)),
                                                          std::is_integral_v<V>, bound, *b)
                           : "";
                     if (!wrong.empty()) {
                         option::fail_option(label + ": " + wrong);
                     }
                 }
             }()),
             ...);
        },
        S::fields());
}

/// The name of the options of S in the messages: "alg 'standard'" for an algorithm, else its
/// label ("ConformWhite").
template <class S>
std::string options_label() {
    if constexpr (requires { S::name; }) {
        return std::string("alg '") + S::name + "'";
    } else {
        return label_of<S>();
    }
}

/// The checks of `s` under `label`: each field, the problem's bounds (if there is a problem), the
/// rules across the common options, then its own validate_across().
template <class S, class... P>
void validate_labelled(const S &s, const std::string &label, const P &...problem) {
    const std::string call = call_of<S>();
    // 1. each field by its option
    std::apply(
        [&](const auto &...f) {
            (option::check_value(label, f.name, f.option, s.*(f.member), call), ...);
        },
        S::fields());
    // 2. the bounds of the problem, then the rules across the common options
    if constexpr (sizeof...(P) == 1 && (HasFields<P> && ...)) {
        (check_problem_relations(label, s, problem), ...);
    }
    option::check_rules(label, given_of(s));
    // 3. the rules of the algorithm itself
    if constexpr (requires { s.validate_across(); }) {
        s.validate_across();
    }
}

} // namespace detail


// The checks of a struct --------------------------------------------------------------------------

/// Refuses the values of `s` that the options of its fields do not allow, then those that break a
/// rule across the common options, then those that its validate_across() refuses, if it has one.
/// Silent with the checks off.
template <class S>
void validate_options(const S &s) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        detail::validate_labelled(s, detail::options_label<S>());
    }
}

/// The checks of validate_options for a call with `problem`: also a value above the field of the
/// problem its option names (time_step at most t_final); an algorithm is named "alg 'standard'".
template <class S, class P>
void validate_options(const S &s, const P &problem) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        detail::validate_labelled(s, detail::options_label<S>(), problem);
    }
}

/// The checks of validate_options(s, problem) for the algorithm that a variant holds.
template <class P, class... Alternatives>
void validate_options(const std::variant<Alternatives...> &algorithm, const P &problem) {
    std::visit([&](const auto &a) { validate_options(a, problem); }, algorithm);
}

/// The options of the algorithm that a variant holds, checked as validate_options does for a
/// struct.
template <class... Alternatives>
void validate_options(const std::variant<Alternatives...> &algorithm) {
    std::visit([](const auto &a) { validate_options(a); }, algorithm);
}

/// The options of S, read from its fields and its defaults.
template <class S>
std::vector<OptionInfo> describe_fields() {
    const S defaults{};
    std::vector<OptionInfo> infos;
    std::apply(
        [&](const auto &...f) {
            (infos.push_back(OptionInfo{
                 f.name, detail::type_name<std::decay_t<decltype(defaults.*(f.member))>>(),
                 f.option.description(),
                 option::requirement_of(
                     f.option,
                     std::is_integral_v<
                         option::element_t<std::decay_t<decltype(defaults.*(f.member))>>>),
                 f.option, detail::default_text(defaults.*(f.member))}),
             ...);
        },
        S::fields());
    return infos;
}

/// The hint that names the candidate closest to `name` by edit distance, if one is close enough
/// (options.cpp has its form), else "".
std::string did_you_mean(const std::string &name, const std::vector<std::string> &candidates);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
