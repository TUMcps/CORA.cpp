// options_by_name - the messages of options given by name: an unknown name, a value of a wrong kind
//
// The parts of from_options that do not depend on the struct: the kind of a value as the messages
// name it, the refusal of a value of the wrong kind, the position of a text among the choices of an
// enum option, and the refusal of a name that is no field, with the closest one.
//
// Syntax:
//           kind = value.kind();
//           detail::refuse_kind(label, name, wanted, value);
//           index = detail::choice_index(label, name, limits, text);
//           detail::refuse_unknown(label, options, fields);
//
// Inputs:
//           value - an option value
//           label - the name in the messages, "LinearSys.reach: alg 'standard'"
//           name - the name of the option
//           wanted - what the member needs, "a float"
//           limits - the option of the field, with its choices
//           text - the text given for an enum option
//           options - the options given
//           fields - the names of the fields
//
// Outputs:
//           kind - "bool", "int", "float", "str", "list" or "object"
//           index - the position of text among the choices
//
// See also: cora/global/options_by_name.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA reads its options from a struct of name-value pairs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options_by_name.h"

#include "cora/global/error.h"
#include "cora/global/options.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The choices of an option, with or without descriptions.
std::vector<std::string> aux_choices(const option::Option &limits) {
    std::vector<std::string> out;
    for (const auto &choice : option::choices_of(limits)) {
        out.push_back(choice.first);
    }
    return out;
}

/// "'a', 'b'": the names quoted, separated by commas.
std::string aux_quoted(const std::vector<std::string> &names) {
    std::string out;
    for (const std::string &c : names) {
        out += (out.empty() ? "'" : ", '") + c + "'";
    }
    return out;
}

/// The argument and the entry of help that a label names: "alg 'standard'" is {"alg", "standard"};
/// none for another label.
std::vector<std::string> aux_topic(const std::string &label) {
    const std::size_t open = label.find(" '");
    if (open == std::string::npos || label.back() != '\'' || label.find(' ') != open) {
        return {};
    }
    return {label.substr(0, open), label.substr(open + 2, label.size() - open - 3)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string OptionValue::kind() const {
    // 1. the name of the alternative the value holds
    static const char *const kinds[] = {"bool", "int", "float", "str", "list", "object"};
    return kinds[value_.index()];
}

namespace detail {

void refuse_kind(const std::string &label, const std::string &name, const std::string &wanted,
                 const OptionValue &value) {
    // 1. what the member needs, and what was given
    CORA_FAIL_HELP(Error::wrong_value,
                   label + ": the option '" + name + "' needs " + wanted + ", got a " +
                       value.kind(),
                   aux_topic(label));
}

std::size_t choice_index(const std::string &label, const std::string &name,
                         const option::Option &limits, const std::string &text) {
    // 1. the choices of the option
    const std::vector<std::string> choices = aux_choices(limits);
    // 2. the position of the text among them
    const auto found = std::find(choices.begin(), choices.end(), text);
    // 3. result: its position, if it is one
    if (found != choices.end()) {
        return static_cast<std::size_t>(found - choices.begin());
    }
    // 4. else refused, with the closest one and all of them
    const std::string hint = did_you_mean(text, choices);
    CORA_FAIL_HELP(Error::wrong_value,
                   label + ": the option '" + name + "' is not '" + text + "'" + hint +
                       (hint.empty() ? "; use " : " Use ") + aux_quoted(choices),
                   aux_topic(label));
}

void refuse_unknown(const std::string &label, const Options &options,
                    const std::vector<std::string> &fields) {
    // 1. each given name must be a field; an unknown one names the closest field
    for (const auto &[name, value] : options) {
        if (std::find(fields.begin(), fields.end(), name) == fields.end()) {
            CORA_FAIL_HELP(Error::redundant_name_value_pair,
                           label + ": unknown option '" + name + "'" + did_you_mean(name, fields),
                           aux_topic(label));
        }
    }
}

} // namespace detail
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
