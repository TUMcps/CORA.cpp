// options_check - what an option allows, in words, and the message of a value that it refuses
//
// The limits of an option (option::Option) decide whether a number, a string or the length of a
// list is allowed; the same limits give the words of the message ("positive and finite") and the
// description that Python shows.
//
// Syntax:
//           std::string wrong = option::violation_of_number(limits, 0.0, false, "0.000000");
//           std::string words = option::requirement_of(limits, false);
//           option::refuse("Standard", "time_step", wrong, limits);
//
// Inputs:
//           limits - the limits of the option
//           value - the number, the string or the count to check
//           integral - whether the values of the option are integers
//           shown - the value as the message shows it
//           label - the algorithm that the message names
//           name - the option that the message names
//           what - what is wrong, as violation_of_number and the others return it
//
// Outputs:
//           wrong - "" if the value is allowed, else "must be positive and finite, got 0.000000"
//           words - the limits in words, "positive and finite"; "" if the value is free
//
// See also: cora/global/options.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: the message of a refused option; CORA's validateOptions has the checks only.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include "cora/global/error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::option {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The limits -------------------------------------------------------------------------------------

/// The names of a '|'-separated list of choices; an empty one between two bars is a choice.
std::vector<std::string> aux_choices(const char *text) {
    std::vector<std::string> names{""};
    for (const char *c = text; *c != '\0'; ++c) {
        if (*c == '|') {
            names.emplace_back();
        } else {
            names.back() += *c;
        }
    }
    return names;
}

/// Whether `value` is on the allowed side of the limit `bound` (below it: `lower`).
bool aux_inside(double value, double bound, bool open, bool lower) {
    if (lower) {
        return open ? value > bound : value >= bound;
    }
    return open ? value < bound : value <= bound;
}

/// Whether a limit of the option is missed; a NaN misses every limit.
bool aux_misses(const Option &limits, double value) {
    return (limits.min && !aux_inside(value, *limits.min, limits.is_min_open(), true)) ||
           (limits.max && !aux_inside(value, *limits.max, limits.is_max_open(), false)) ||
           (limits.is_finite() && !std::isfinite(value));
}


// The words --------------------------------------------------------------------------------------

/// The lower limit in words: "positive", "nonnegative", "at least 2".
std::string aux_lower_words(const Option &limits, bool integral) {
    const bool zero = *limits.min == 0 && !integral;
    if (limits.is_min_open()) {
        return zero ? "positive" : "greater than " + show_number(*limits.min);
    }
    return zero ? "nonnegative" : "at least " + show_number(*limits.min);
}

/// The one limit that a list has in words, "positive", "at most 5"; "" if it has none.
std::string aux_one_limit_words(const Option &limits, bool integral) {
    if (limits.min) {
        return aux_lower_words(limits, integral);
    }
    if (limits.max) {
        return std::string(limits.is_max_open() ? "less than " : "at most ") +
               show_number(*limits.max);
    }
    return "";
}

/// The choices as the message lists them: 'a' 'b' ''.
std::string aux_choice_list(const std::vector<std::pair<std::string, std::string>> &choices,
                            const char *last) {
    std::string list;
    for (std::size_t k = 0; k < choices.size(); ++k) {
        const std::string separator = k == 0 ? "" : k + 1 == choices.size() ? last : ", ";
        list += separator + "'" + choices[k].first + "'" +
                (choices[k].second.empty() ? "" : " (" + choices[k].second + ")");
    }
    return list;
}

/// Both limits in words: "2 or 3" for two integers in a row, else "in [0, 1]".
/// The choices of `limits` that have a description given with them.
std::vector<std::pair<std::string, std::string>> aux_described(const Option &limits) {
    std::vector<std::pair<std::string, std::string>> out;
    for (const Described &d : limits.described) {
        if (d.name != nullptr) {
            out.emplace_back(d.name, d.doc != nullptr ? d.doc : "");
        }
    }
    return out;
}

/// The names as choices without descriptions.
std::vector<std::pair<std::string, std::string>>
aux_undescribed(const std::vector<std::string> &names) {
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(names.size());
    for (const std::string &name : names) {
        out.emplace_back(name, "");
    }
    return out;
}

/// The names of the choices.
std::vector<std::string>
aux_names(const std::vector<std::pair<std::string, std::string>> &choices) {
    std::vector<std::string> out;
    out.reserve(choices.size());
    for (const auto &c : choices) {
        out.push_back(c.first);
    }
    return out;
}

/// The words of a requirement without a trailing "finite": "positive and finite" is "positive".
std::string aux_without_finite(std::string words) {
    for (const std::string tail : {" and finite", "finite"}) {
        if (words.size() >= tail.size() &&
            words.compare(words.size() - tail.size(), tail.size(), tail) == 0) {
            words.erase(words.size() - tail.size());
        }
    }
    return words;
}

std::string aux_range_words(const Option &limits, bool integral) {
    const bool pair = integral && !limits.is_min_open() && !limits.is_max_open() &&
                      *limits.max == *limits.min + 1;
    if (pair) {
        return show_number(*limits.min) + " or " + show_number(*limits.max);
    }
    return std::string("in ") + (limits.is_min_open() ? "(" : "[") + show_number(*limits.min) +
           ", " + show_number(*limits.max) + (limits.is_max_open() ? ")" : "]");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The numbers -------------------------------------------------------------------------------------

std::string show_number(double value) {
    // 1. a stream that writes a number with the digits it needs
    std::ostringstream out;
    out.precision(15);
    // 2. the number
    out << value;
    // 3. as text
    return out.str();
}

std::vector<std::pair<std::string, std::string>> choices_of(const Option &limits) {
    // 1. the choices with descriptions
    std::vector<std::pair<std::string, std::string>> out = aux_described(limits);
    // 2. else the names separated by '|'
    if (out.empty() && limits.choices != nullptr) {
        out = aux_undescribed(aux_choices(limits.choices));
    }
    // 3. result
    return out;
}

std::string requirement_of(const Option &limits, bool integral) {
    // 1. the choices of a string option
    const std::vector<std::pair<std::string, std::string>> choices = choices_of(limits);
    // 2. a string option: its choices
    if (!choices.empty()) {
        return aux_choice_list(choices, " or ");
    }
    // 3. both limits as a range
    if (limits.min && limits.max) {
        return aux_range_words(limits, integral);
    }

    // 4. the one limit that is there
    std::string words = aux_one_limit_words(limits, integral);

    // 5. a finite value
    if (limits.is_finite() && !integral) {
        words += words.empty() ? "finite" : " and finite";
    }

    // 6. the words
    return words;
}


// The violations ----------------------------------------------------------------------------------

std::string violation_of_number(const Option &limits, double value, bool integral,
                                const std::string &shown) {
    // 1. nothing is wrong inside the limits
    if (!aux_misses(limits, value)) {
        return "";
    }

    // 2. what is allowed, in words
    const std::string words = requirement_of(limits, integral);

    // 3. what is wrong
    return (words.rfind("in ", 0) == 0 ? "must lie " : "must be ") + words + ", got " + shown;
}

std::string violation_of_size(const Option &limits, std::size_t count) {
    // 1. an exact number of entries
    if (limits.size && count != *limits.size) {
        return "must have " + std::to_string(*limits.size) + " entries, got " +
               std::to_string(count);
    }

    // 2. a least number of entries
    if (count < limits.least_entries()) {
        return limits.least_entries() == 1
                   ? std::string("must not be empty")
                   : "must have at least " + std::to_string(limits.least_entries()) +
                         " entries, got " + std::to_string(count);
    }

    // 3. the number is allowed
    return "";
}

std::string violation_of_choice(const Option &limits, const std::string &value) {
    // 1. the choices and their names; any string if there are none
    const std::vector<std::pair<std::string, std::string>> choices = choices_of(limits);
    const std::vector<std::string> names = aux_names(choices);

    // 2. the value is one of them
    if (choices.empty() || std::find(names.begin(), names.end(), value) != names.end()) {
        return "";
    }

    // 3. what is wrong, with the choices and the closest one
    const std::string hint = did_you_mean(value, names);
    const std::size_t quote = hint.find('\'');
    return "must be one of " + aux_choice_list(choices, ", ") + ", got '" + value + "'" +
           (hint.empty() ? "" : ". Did you mean " + hint.substr(quote, hint.size() - quote - 1));
}

std::string violation_of_problem(const std::string &name, const Option &limits, double value,
                                 bool integral, const std::string &bound_name, double bound) {
    // 1. nothing is wrong up to the bound
    if (value <= bound) {
        return "";
    }

    // 2. the limits of the option, without "finite", and the bound
    const std::string words = aux_without_finite(requirement_of(limits, integral));

    // 3. what is wrong, and how to fix it
    const std::string example =
        limits.example != nullptr ? ", e.g. " + name + "=" + limits.example : "";
    return name + " must be " + (words.empty() ? "" : words + " and ") + "at most " + bound_name +
           " (" + show_number(bound) + "), got " + show_number(value) + ".\n  Use a smaller " +
           name + example + ", or a larger " + bound_name + ".";
}

void fail_option(const std::string &message) {
    // 1. the error
    CORA_FAIL(Error::wrong_value, message);
}

void refuse(const std::string &label, const std::string &name, const std::string &what,
            const Option &limits, const std::string &call) {
    // 1. the option and what is wrong
    std::string message = (label.empty() ? "" : label + ": ") + name + " " + what;

    // 2. the call that would work, if the option has one
    if (limits.example != nullptr) {
        message +=
            "; e.g. " + (call.empty() ? label : call) + "{." + name + " = " + limits.example + "}";
    }

    // 3. the error
    CORA_FAIL(Error::wrong_value, message);
}

} // namespace cora::option

// ---------------------------------------  END OF CODE  ---------------------------------------- //
