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
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::options {
// The limits --------------------------------------------------------------------------------------

/// The limits and the words of an option, without the type of its values: what the messages and
/// the descriptions for Python are made of.
struct Limits {
    /// What the option means.
    const char *doc = "";
    /// The least value (of each element of a list), if any.
    std::optional<double> min{};
    /// The largest value (of each element of a list), if any.
    std::optional<double> max{};
    /// Whether min itself is refused.
    bool min_open = false;
    /// Whether max itself is refused.
    bool max_open = false;
    /// Whether an infinite or NaN value is refused.
    bool finite = false;
    /// The fewest entries of a list.
    std::size_t min_size = 0;
    /// The exact number of entries of a list, if any.
    std::optional<std::size_t> size{};
    /// The value of the example of the message, `{.name = example}`; none: no example.
    const char *example = nullptr;
    /// The admissible strings of a string option, separated by '|'; none: any string.
    const char *choices = nullptr;
};


// The options -------------------------------------------------------------------------------------

/// The element of a value: itself, or what a std::vector holds.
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

/// What an option of values of type E allows and means; a list of E is checked entry by entry.
template <class E>
struct Option {
    /// The type of one value.
    using value_type = E;

    /// What a changed copy (`but`) replaces: each member that is set takes the place of the one of
    /// the option.
    struct Change {
        /// The new description.
        std::optional<const char *> doc{};
        /// The new least value.
        std::optional<double> min{};
        /// The new largest value.
        std::optional<double> max{};
        /// Whether the new least value is refused itself.
        std::optional<bool> min_open{};
        /// Whether the new largest value is refused itself.
        std::optional<bool> max_open{};
        /// Whether an infinite value is refused.
        std::optional<bool> finite{};
        /// The new fewest entries of a list.
        std::optional<std::size_t> min_size{};
        /// The new exact number of entries of a list.
        std::optional<std::size_t> size{};
        /// The new value of the example of the message.
        std::optional<const char *> example{};
        /// The new admissible strings.
        std::optional<const char *> choices{};
    };

    /// What the option means, once for every algorithm that uses it.
    const char *doc = "";
    /// The least value, if any.
    std::optional<double> min{};
    /// The largest value, if any.
    std::optional<double> max{};
    /// Whether min itself is refused.
    bool min_open = false;
    /// Whether max itself is refused.
    bool max_open = false;
    /// Whether an infinite or NaN value is refused.
    bool finite = false;
    /// The fewest entries of a list.
    std::size_t min_size = 0;
    /// The exact number of entries of a list, if any.
    std::optional<std::size_t> size{};
    /// The value of the example of the message, `{.name = example}`; none: no example.
    const char *example = nullptr;
    /// The admissible strings of a string option, separated by '|'; none: any string.
    const char *choices = nullptr;

    /// The same option with the members of `c` that are set changed, the rest kept.
    constexpr Option but(const Change &c) const {
        Option o = *this;
        o.doc = c.doc.value_or(doc);
        o.min = c.min ? c.min : min;
        o.max = c.max ? c.max : max;
        o.min_open = c.min_open.value_or(min_open);
        o.max_open = c.max_open.value_or(max_open);
        o.finite = c.finite.value_or(finite);
        o.min_size = c.min_size.value_or(min_size);
        o.size = c.size ? c.size : size;
        o.example = c.example.value_or(example);
        o.choices = c.choices.value_or(choices);
        return o;
    }

    /// The limits without the type.
    constexpr Limits limits() const {
        return {doc, min, max, min_open, max_open, finite, min_size, size, example, choices};
    }
};


// The builders ------------------------------------------------------------------------------------

/// A value of at least `least`.
template <class E>
constexpr Option<E> at_least(E least) {
    return Option<E>{.min = static_cast<double>(least)};
}

/// A value above 0, and finite if it is a floating-point number.
template <class E>
constexpr Option<E> positive() {
    return Option<E>{.min = 0, .min_open = true, .finite = true};
}

/// A value of at least 0, and finite if it is a floating-point number.
template <class E>
constexpr Option<E> nonnegative() {
    return Option<E>{.min = 0, .finite = true};
}

/// A value of at most `most`.
template <class E>
constexpr Option<E> at_most(E most) {
    return Option<E>{.max = static_cast<double>(most)};
}

/// A value from `least` to `most`, both allowed.
template <class E>
constexpr Option<E> range(E least, E most) {
    return Option<E>{.min = static_cast<double>(least), .max = static_cast<double>(most)};
}

/// A value from `least` to `most`, neither allowed.
template <class E>
constexpr Option<E> open_range(E least, E most) {
    return Option<E>{.min = static_cast<double>(least),
                     .max = static_cast<double>(most),
                     .min_open = true,
                     .max_open = true};
}

/// One of the strings of `names` (separated by '|'; an empty one between two bars is allowed).
constexpr Option<std::string> one_of(const char *names) {
    return Option<std::string>{.choices = names};
}

/// A list of at least `count` entries, each allowed by the option of its element.
template <class E>
constexpr Option<E> at_least_entries(std::size_t count) {
    return Option<E>{.min_size = count};
}

/// A list of exactly `count` entries.
template <class E>
constexpr Option<E> entries(std::size_t count) {
    return Option<E>{.size = count};
}


// The checks --------------------------------------------------------------------------------------

/// The number as the messages show it, 0.5, 1e-10, 3.
std::string show_number(double value);

/// Raises Error::wrong_value for the option `name` of the struct `label`: "label: name what";
/// `limits.example` adds the call that would work.
[[noreturn]] void refuse(const std::string &label, const std::string &name, const std::string &what,
                         const Limits &limits);

/// "" if `value` is allowed by `limits`, else what is wrong, "must be positive and finite, got 0".
std::string violation_of_number(const Limits &limits, double value, bool integral,
                                const std::string &shown);

/// "" if `count` entries are allowed by `limits`, else what is wrong.
std::string violation_of_size(const Limits &limits, std::size_t count);

/// "" if `value` is one of the choices of `limits` (or there are none), else what is wrong.
std::string violation_of_choice(const Limits &limits, const std::string &value);

/// The limits in words, "positive and finite", "2 or 3", "in (0, 1)"; "" if the value is free.
std::string requirement_of(const Limits &limits, bool integral);

/// Checks one value (or each entry of a list) against its option; raises if one is refused.
template <class E, class V>
void check_value(const std::string &label, const std::string &name, const Option<E> &option,
                 const V &value) {
    const Limits limits = option.limits();
    if constexpr (std::is_same_v<V, std::vector<E>>) {
        const std::string wrong = violation_of_size(limits, value.size());
        if (!wrong.empty()) {
            refuse(label, name, wrong, limits);
        }
        for (const E &entry : value) {
            check_value(label, name, option, entry);
        }
    } else if constexpr (std::is_same_v<V, bool>) {
        // a flag has no limits
    } else if constexpr (std::is_arithmetic_v<V>) {
        const std::string wrong = violation_of_number(limits, static_cast<double>(value),
                                                      std::is_integral_v<V>, std::to_string(value));
        if (!wrong.empty()) {
            refuse(label, name, wrong, limits);
        }
    } else if constexpr (std::is_same_v<V, std::string>) {
        const std::string wrong = violation_of_choice(limits, value);
        if (!wrong.empty()) {
            refuse(label, name, wrong, limits);
        }
    }
}

} // namespace cora::options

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
    options::Option<options::element_t<T>> option{};
};

/// The field `name` of `member`, with the check and the description of `option`.
template <class S, class T>
constexpr Field<S, T> field(const char *name, T S::*member,
                            options::Option<options::element_t<T>> option = {}) {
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
    options::Limits limits;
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
    } else if constexpr (std::is_same_v<T, options::element_t<T>>) {
        return "object";
    } else {
        return "list[" + type_name<options::element_t<T>>() + "]";
    }
}

/// A default value as text, "" if it has none.
template <class T>
std::string default_text(const T &value) {
    if constexpr (std::is_same_v<T, bool>) {
        return value ? "true" : "false";
    } else if constexpr (std::is_arithmetic_v<T>) {
        return options::show_number(static_cast<double>(value));
    } else if constexpr (std::is_same_v<T, std::string>) {
        return "\"" + value + "\"";
    } else if constexpr (std::is_same_v<T, std::vector<options::element_t<T>>> &&
                         !std::is_same_v<T, options::element_t<T>>) {
        std::string text;
        for (const auto &entry : value) {
            text += (text.empty() ? "" : ", ") + default_text(entry);
        }
        return "[" + text + "]";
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
/// validate() refuses, if it has one: the rules across options. Silent with the checks off.
template <class S>
void validate_options(const S &s) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        const std::string label = detail::label_of<S>();
        std::apply(
            [&](const auto &...f) {
                (options::check_value(label, f.name, f.option, s.*(f.member)), ...);
            },
            S::fields());
        if constexpr (requires { s.validate(); }) {
            s.validate();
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
                 f.option.doc,
                 options::requirement_of(
                     f.option.limits(),
                     std::is_integral_v<typename std::decay_t<decltype(f.option)>::value_type>),
                 f.option.limits(), detail::default_text(defaults.*(f.member))}),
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
