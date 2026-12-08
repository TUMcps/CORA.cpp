// options - the field lists of option structs, with what each option allows and means
//
// A problem or an algorithm is a plain struct of options with defaults. Its static fields() lists
// every member once, by name, so the Python bindings build the struct from keyword arguments, and
// an unknown keyword is refused with the closest name. A field can carry an Option, which holds
// the description and the limits of its value: the check is part of the field, validate_options
// runs it, and Python reads the same limits and descriptions. A common option (time_step, ...) is
// one Option defined once; an algorithm lists the ones it uses, as is or with a detail changed.
//
// Syntax:
//           static constexpr auto fields() { return std::make_tuple(field("time_step",
//             &S::time_step, options::time_step), field("damping", &S::damping,
//             options::range(0.0, 1.0))); }
//           options::time_step.but({.min = 0.5})
//           validate_options(alg);
//           std::vector<OptionInfo> infos = describe_fields<S>();
//           std::string hint = did_you_mean("time_stp", {"time_step", "t_final"});
//
// See also: cont_dynamics/cont_dynamics.h, cont_dynamics/algorithms/common_options.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA checks its structs at run time against a table (validateOptions).

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"

#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::option {
// The option -------------------------------------------------------------------------------------

/// What an option allows and means: the description and the limits of its value (of each entry of
/// a list). A member that is not mentioned is unset, so `but` can tell it from one that is set to
/// its default: {.min_open = false} allows the least value itself (a closed limit), {} keeps the
/// limit.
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

/// "" if `value` is one of the choices of `limits` (or there are none), else what is wrong.
std::string violation_of_choice(const Option &limits, const std::string &value);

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
        const std::string wrong = violation_of_number(limits, static_cast<double>(value),
                                                      std::is_integral_v<V>, std::to_string(value));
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

} // namespace detail


// The checks of a struct --------------------------------------------------------------------------

/// Refuses the values of `s` that the options of its fields do not allow, then those that its
/// validate_across() refuses, if it has one: the rules across options. Silent with the checks off.
template <class S>
void validate_options(const S &s) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        const std::string label = detail::label_of<S>(), call = detail::call_of<S>();
        std::apply(
            [&](const auto &...f) {
                (option::check_value(label, f.name, f.option, s.*(f.member), call), ...);
            },
            S::fields());
        if constexpr (requires { s.validate_across(); }) {
            s.validate_across();
        }
    }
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

/// " (did you mean 'x'?)" for the candidate closest to `name` by edit distance, if one is close
/// enough, else "".
std::string did_you_mean(const std::string &name, const std::vector<std::string> &candidates);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
