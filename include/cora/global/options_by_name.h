// options_by_name - options given by name and value, set into an option struct through its fields
//
// Where an algorithm is chosen by its name (from Python, a settings file, a loop over names), its
// options come as names and values, not as the members of its struct. Options maps each name to an
// OptionValue: a flag, a whole number, a number, a text, a list of values, or an object of the
// library (std::any) for an option of another type. from_options<S> makes the struct S from its
// defaults and sets each named member through S::fields(), the list the checks use: a number for a
// floating-point member, a whole number for an integral one, a text for a string or an enum (its
// position among the choices of the field's option), a list for a std::vector or a std::array (a
// single value is a list of one), and the object itself for any other type. An unknown name is
// refused with the closest one, a value of the wrong kind with what the member needs. The values
// are not checked against the limits here: validate_options does that, as for a struct.
//
// Syntax:
//           S s = from_options<S>(options, label);
//           Options options = {{"time_step", 0.1}, {"taylor_terms", 4}};
//
// Inputs:
//           options - the options by name
//           label - the name in the messages, "LinearSys.reach: alg 'standard'"
//
// Outputs:
//           s - the struct with its defaults and the options given
//
// See also: options.h, registry.h, cont_dynamics/algorithms/register_algorithm.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA reads its options from a struct of name-value pairs.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cora {
// The values --------------------------------------------------------------------------------------

/// One value of an option given by name: a flag, a whole number, a number, a text, a list of
/// values, or an object of the library for an option of another type.
class OptionValue {
  public:
    /// A list of values.
    using List = std::vector<OptionValue>;
    /// What the value holds.
    using Value = std::variant<bool, int64_t, double, std::string, List, std::any>;

    /// A flag.
    OptionValue(bool value) : value_(value) {} // NOLINT(google-explicit-constructor): a value

    /// A whole number.
    template <class T>
        requires(std::is_integral_v<T> && !std::is_same_v<T, bool>)
    OptionValue(T value) // NOLINT(google-explicit-constructor): a value
        : value_(static_cast<int64_t>(value)) {}

    /// A number.
    template <class T>
        requires std::is_floating_point_v<T>
    OptionValue(T value) // NOLINT(google-explicit-constructor): a value
        : value_(static_cast<double>(value)) {}

    /// A text.
    OptionValue(const char *value) // NOLINT(google-explicit-constructor): a value
        : value_(std::string(value)) {}

    /// A text.
    OptionValue(std::string value) // NOLINT(google-explicit-constructor): a value
        : value_(std::move(value)) {}

    /// A list of values.
    OptionValue(List value) // NOLINT(google-explicit-constructor): a value
        : value_(std::move(value)) {}

    /// A list of numbers.
    OptionValue(const std::vector<double> &value) // NOLINT(google-explicit-constructor): a value
        : value_(List(value.begin(), value.end())) {}

    /// An object of the library, for an option of a type that is no number, text or list (a
    /// function, not a constructor: a constructor from std::any would make OptionValue's own copy
    /// ask whether std::any can hold an OptionValue).
    static OptionValue object(std::any value) {
        OptionValue out(false);
        out.value_ = std::move(value);
        return out;
    }

    /// What the value holds.
    const Value &value() const { return value_; }

    /// The kind of the value as the messages name it: "bool", "int", "float", "str", "list" or
    /// "object".
    std::string kind() const;

  private:
    /// The value.
    Value value_;
};

/// The options of an algorithm chosen by name: each name with its value.
using Options = std::map<std::string, OptionValue, std::less<>>;


// The conversion ----------------------------------------------------------------------------------

namespace detail {

/// Raises Error::wrong_value: the option `name` of `label` needs `wanted`, not what `value` is.
[[noreturn]] void refuse_kind(const std::string &label, const std::string &name,
                              const std::string &wanted, const OptionValue &value);

/// The position of `text` among the choices of `limits` (separated by '|'); refused if it is none.
std::size_t choice_index(const std::string &label, const std::string &name,
                         const option::Option &limits, const std::string &text);

/// Refuses the names of `options` that are no field: the closest name, and all of them.
void refuse_unknown(const std::string &label, const Options &options,
                    const std::vector<std::string> &fields);

/// Whether T is a std::vector.
template <class T>
struct IsVector : std::false_type {};

/// A std::vector is one.
template <class U, class A>
struct IsVector<std::vector<U, A>> : std::true_type {};

/// Whether T is a std::array.
template <class T>
struct IsArray : std::false_type {};

/// A std::array is one.
template <class U, std::size_t N>
struct IsArray<std::array<U, N>> : std::true_type {};

/// The value as a T: a member of an option struct (see the description of the file).
template <class T>
T value_as(const std::string &label, const std::string &name, const option::Option &limits,
           const OptionValue &value) {
    const OptionValue::Value &v = value.value();
    // a flag, a whole number, a number, a text or a choice of an enum
    if constexpr (std::is_same_v<T, bool>) {
        if (const bool *b = std::get_if<bool>(&v)) {
            return *b;
        }
        refuse_kind(label, name, "a bool", value);
    } else if constexpr (std::is_integral_v<T>) {
        // a whole number
        if (const int64_t *i = std::get_if<int64_t>(&v)) {
            return static_cast<T>(*i);
        }
        refuse_kind(label, name, "an int", value);
    } else if constexpr (std::is_floating_point_v<T>) {
        if (const double *d = std::get_if<double>(&v)) {
            return static_cast<T>(*d);
        }
        if (const int64_t *i = std::get_if<int64_t>(&v)) {
            return static_cast<T>(*i);
        }
        refuse_kind(label, name, "a float", value);
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (const std::string *s = std::get_if<std::string>(&v)) {
            return *s;
        }
        refuse_kind(label, name, "a str", value);
    } else if constexpr (std::is_enum_v<T>) {
        if (const std::string *s = std::get_if<std::string>(&v)) {
            return static_cast<T>(choice_index(label, name, limits, *s));
        }
        refuse_kind(label, name, "a str", value);
    } else if constexpr (IsVector<T>::value || IsArray<T>::value) {
        // a list: each entry converted, a single value as a list of one
        using U = typename T::value_type;
        const OptionValue::List *list = std::get_if<OptionValue::List>(&v);
        const OptionValue::List single = list ? OptionValue::List{} : OptionValue::List{value};
        const OptionValue::List &entries = list ? *list : single;
        T out{};
        if constexpr (IsArray<T>::value) {
            if (entries.size() != out.size()) {
                refuse_kind(label, name, "a list of " + std::to_string(out.size()), value);
            }
            for (std::size_t i = 0; i < out.size(); ++i) {
                out[i] = value_as<U>(label, name, limits, entries[i]);
            }
        } else {
            for (const OptionValue &entry : entries) {
                out.push_back(value_as<U>(label, name, limits, entry));
            }
        }
        return out;
    } else {
        // an object of the library of exactly the member's type
        if (const std::any *a = std::get_if<std::any>(&v)) {
            if (const T *t = std::any_cast<T>(a)) {
                return *t;
            }
        }
        refuse_kind(label, name, "an object of its own type", value);
    }
}

} // namespace detail

/// The struct S with its defaults and the options given by name, set through S::fields(); an
/// unknown name or a value of the wrong kind raises Error::wrong_value.
template <class S>
S from_options(const Options &options, const std::string &label) {
    // 1. no name that is not a field
    detail::refuse_unknown(label, options, field_names<S>());
    // 2. each given field set from its value
    S s{};
    std::apply(
        [&](const auto &...f) {
            (([&] {
                 const auto found = options.find(f.name);
                 if (found != options.end()) {
                     using T = std::decay_t<decltype(s.*(f.member))>;
                     s.*(f.member) = detail::value_as<T>(label, f.name, f.option, found->second);
                 }
             }()),
             ...);
        },
        S::fields());
    // 3. result
    return s;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
