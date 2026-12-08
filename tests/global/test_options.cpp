// test_options - the checks and the descriptions of the options that a field carries
//
// An option is the check and the description of a field, defined once and listed by every struct
// that uses it: its limits refuse a wrong value with a message that names the struct and the
// option, `but` changes one detail of a common option for one struct only, the rules across options
// stay in validate(), and describe_fields reads the same limits for Python.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's validateOptions checks all algorithms by one table of its own.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <limits>
#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A common option, defined once: a positive finite step with an example.
inline constexpr options::Option<double> step{
    .doc = "the step size", .min = 0, .min_open = true, .finite = true, .example = "0.01"};

/// A common count of at least one.
inline constexpr options::Option<int> terms{.doc = "the number of terms", .min = 1};

/// A struct that uses the common options, one with a detail changed and two of its own.
struct Algorithm {
    double time_step = 0;
    int taylor_terms = 10;
    int order = 50;
    double damping = 0.5;
    std::vector<double> gains{0.8, 0.9};
    std::string mode = "fast";
    int first = 1;
    int last = 4;

    static constexpr const char *name = "my_algorithm";
    static constexpr const char *type = "MyAlgorithm";

    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Algorithm::time_step, step),
                               field("taylor_terms", &Algorithm::taylor_terms, terms),
                               field("order", &Algorithm::order, terms.but({.min = 2})),
                               field("damping", &Algorithm::damping, options::range(0.0, 1.0)),
                               field("gains", &Algorithm::gains, options::entries<double>(2)),
                               field("mode", &Algorithm::mode, options::one_of("fast|tight")),
                               field("first", &Algorithm::first), field("last", &Algorithm::last));
    }

    /// A rule across options.
    void validate() const {
        if (!(first <= last)) {
            CORA_FAIL(Error::wrong_value, std::string(type) + ": first must not exceed last");
        }
    }
};

/// The message of the error that validate_options raises for `a`, "" if it raises none.
std::string aux_message(const Algorithm &a) {
    try {
        validate_options(a);
    } catch (const Error &e) {
        return e.what();
    }
    return "";
}

/// Whether the message of `a` contains `part`.
bool aux_says(const Algorithm &a, const std::string &part) {
    return aux_message(a).find(part) != std::string::npos;
}

/// A common option refuses a value outside its limits, and the message says what is allowed.
void common_option_refuses() {
    check(raises([] { validate_options(Algorithm{.time_step = 0}); }, Error::wrong_value),
          "time_step 0 is refused");
    check(aux_says({.time_step = 0},
                   "MyAlgorithm: time_step must be positive and finite, got 0.000000; e.g. "
                   "MyAlgorithm{.time_step = 0.01}"),
          "the message names the struct, the limits, the value and an example");
    check(aux_says({.time_step = std::numeric_limits<double>::infinity()}, "positive and finite"),
          "an infinite step is refused");
    check(aux_says({.time_step = std::numeric_limits<double>::quiet_NaN()}, "positive and finite"),
          "NaN is refused");
    check(aux_message({.time_step = 0.1}).empty(), "a valid step passes");
    check(aux_says({.time_step = 0.1, .taylor_terms = 0},
                   "MyAlgorithm: taylor_terms must be at least 1, got 0"),
          "an integer count says at least");
}

/// `but` changes one detail for the struct that asks, and keeps the rest of the option.
void but_changes_one_detail() {
    check(aux_says({.time_step = 0.1, .order = 1}, "order must be at least 2, got 1"),
          "the changed minimum applies");
    check(aux_message({.time_step = 0.1, .order = 2}).empty(), "the changed minimum allows 2");
    check(terms.but({.min = 2}).doc == std::string("the number of terms"),
          "the description is kept");
    check(terms.min.value() == 1, "the common option is not changed by a copy");
    const options::Option<double> loose = step.but({.min = 0, .min_open = false});
    check(!loose.min_open && loose.finite && loose.example != nullptr,
          "the other details are kept");
}

/// The builders of an own option: ranges, lists and choices.
void own_options() {
    check(aux_says({.time_step = 0.1, .damping = 2}, "damping must lie in [0, 1], got 2.000000"),
          "a closed range");
    check(aux_says({.time_step = 0.1, .gains = {1.0}}, "gains must have 2 entries, got 1"),
          "the number of entries of a list");
    check(aux_says({.time_step = 0.1, .mode = "slow"},
                   "mode must be one of 'fast' 'tight', got 'slow'"),
          "a string from a list of choices");
    check(options::requirement_of(options::range(2, 3).limits(), true) == "2 or 3",
          "two integers are named as 2 or 3");
    check(options::requirement_of(options::open_range(0.0, 1.0).limits(), false) == "in (0, 1)",
          "an open range");
    check(options::requirement_of(options::nonnegative<double>().limits(), false) ==
              "nonnegative and finite",
          "nonnegative and finite");
    check(options::requirement_of(options::positive<double>().limits(), false) ==
              "positive and finite",
          "positive and finite");
    check(options::requirement_of(options::Option<double>{}.limits(), false).empty(),
          "a free value has no requirement");
}

/// A rule across options runs after the checks of the fields.
void rules_across_options() {
    check(aux_says({.time_step = 0.1, .first = 5, .last = 2}, "first must not exceed last"),
          "validate() runs");
    check(aux_says({.time_step = 0, .first = 5, .last = 2}, "time_step"),
          "the fields are checked first");
}

/// With the checks off nothing is refused: the caller owns the numbers.
void checks_are_switchable() {
    const ChecksScope off(false);
    check(
        !test::throws([] { validate_options(Algorithm{.time_step = -1, .first = 5, .last = 2}); }),
        "nothing is refused with the checks off");
}

/// The options are described with their types, limits, descriptions and defaults.
void options_are_described() {
    const std::vector<OptionInfo> infos = describe_fields<Algorithm>();
    check(infos.size() == 8, "one entry per field");
    check(infos[0].name == "time_step" && infos[0].type == "float" &&
              infos[0].requirement == "positive and finite" && infos[0].doc == "the step size" &&
              infos[0].default_value == "0",
          "the common option: name, type, limits, description, default");
    check(infos[1].type == "int" && infos[1].requirement == "at least 1" &&
              infos[1].default_value == "10",
          "an integer option");
    check(infos[2].requirement == "at least 2" && infos[2].doc == "the number of terms",
          "a changed option reports its change");
    check(infos[3].requirement == "in [0, 1]" && infos[3].limits.max.value() == 1,
          "the limits are readable");
    check(infos[4].type == "list[float]" && infos[4].default_value == "[0.8, 0.9]",
          "a list option");
    check(infos[5].type == "str" && std::string(infos[5].limits.choices) == "fast|tight" &&
              infos[5].default_value == "\"fast\"",
          "a string option with its choices");
    check(infos[6].requirement.empty() && infos[6].doc.empty(), "an option without limits");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    common_option_refuses();
    but_changes_one_detail();
    own_options();
    rules_across_options();
    checks_are_switchable();
    options_are_described();
    return test::finish("options");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
