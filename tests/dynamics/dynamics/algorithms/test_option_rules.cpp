// test_option_rules - the messages that refuse options, one of each kind, in full
//
// Each kind of check of the options has its message asserted in full: a limit of one option, the
// bound by the problem (time_step at most t_final), a rule across the common options (tensor_order
// 3 needs error_order and intermediate_order), a string choice with its descriptions and the
// closest one, an unknown option by name, and the rule of an algorithm of one's own
// (validate_across). The rules match the options by their kind: an option of one's own with the
// name tensor_order is no common option and gets no rule.

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <any>
#include <array>
#include <cstdio>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The message of the error that `f` raises, "" if it raises none.
std::string aux_message(const std::function<void()> &f) {
    try {
        f();
    } catch (const Error &e) {
        return e.message();
    }
    return "";
}

/// Whether `f` raises with exactly `expected`; prints both if not.
bool aux_says(const std::function<void()> &f, const std::string &expected) {
    const std::string got = aux_message(f);
    if (got != expected) {
        std::printf("  expected: %s\n  got:      %s\n", expected.c_str(), got.c_str());
    }
    return got == expected;
}

/// An algorithm of one's own: tensor_order as a common option, and a rule of its own.
struct MyAlgorithm {
    double time_step = 0.1;
    int tensor_order = 2;
    int error_order = 0;
    int intermediate_order = 0;
    int first = 0;
    int last = 0;
    static constexpr const char *name = "mine";
    static constexpr auto fields() {
        namespace o = alg::options;
        return std::make_tuple(
            field("time_step", &MyAlgorithm::time_step, o::time_step),
            field("tensor_order", &MyAlgorithm::tensor_order, o::tensor_order),
            field("error_order", &MyAlgorithm::error_order, o::error_order),
            field("intermediate_order", &MyAlgorithm::intermediate_order, o::intermediate_order),
            field("first", &MyAlgorithm::first), field("last", &MyAlgorithm::last));
    }
    /// The rule of its own.
    void validate_across() const {
        if (first > last) {
            option::fail_option(
                "mine: first must not exceed last, got first=" + std::to_string(first) +
                ", last=" + std::to_string(last) + ".\n  Use first <= last.");
        }
    }
};

/// The same options with names alone: no common option, so no rule applies.
struct ByNameOnly {
    int tensor_order = 3;
    int error_order = 0;
    int intermediate_order = 0;
    static constexpr const char *name = "by_name_only";
    static constexpr auto fields() {
        return std::make_tuple(field("tensor_order", &ByNameOnly::tensor_order),
                               field("error_order", &ByNameOnly::error_order),
                               field("intermediate_order", &ByNameOnly::intermediate_order));
    }
};

/// The kinds of members that options by name convert: each one of them.
struct Mixed {
    enum class Mode { fast, exact };
    bool flag = false;
    int count = 1;
    double step = 0.5;
    std::string text = "a";
    Mode mode = Mode::fast;
    std::vector<double> list;
    std::array<double, 2> pair{};
    Tensor tensor;
    static constexpr auto fields() {
        return std::make_tuple(
            field("flag", &Mixed::flag), field("count", &Mixed::count), field("step", &Mixed::step),
            field("text", &Mixed::text),
            field("mode", &Mixed::mode, option::one_of({{"fast", "quick"}, {"exact", "slow"}})),
            field("list", &Mixed::list), field("pair", &Mixed::pair),
            field("tensor", &Mixed::tensor));
    }
};

} // namespace


/// A limit, the bound by the problem and an unknown option by name, in LinearSys.reach.
void the_messages_of_linear_reach() {
    const LinearSys sys(Tensor({{-1.0}}));
    const ReachProblem<> p{.initial_set = sets::Zonotope(Tensor({1.0}), Tensor({{0.1}})),
                           .t_final = 1.2};
    check(aux_says([&] { (void)sys.reach(p, alg::Standard{.time_step = 0}); },
                   "LinearSys.reach: alg 'standard': time_step must be positive and finite, got 0; "
                   "e.g. alg::Standard{.time_step = 0.01}"),
          "a limit");
    check(
        aux_says([&] { (void)sys.reach(p, alg::Standard{.time_step = 2.0}); },
                 "LinearSys.reach: alg 'standard': time_step must be positive and at most t_final "
                 "(1.2), got 2.\n  Use a smaller time_step, e.g. time_step=0.01, or a larger "
                 "t_final."),
        "the bound by the problem");
    check(aux_says([&] { (void)sys.reach(p, "standard", {{"time_stp", 0.1}}); },
                   "LinearSys.reach: alg 'standard': unknown option 'time_stp'; did you mean "
                   "'time_step'?"),
          "an unknown option by name");
}

/// A rule across the common options, matched by kind, and the rule of one's own.
void the_rules_across_options() {
    const ReachProblem<> p{.initial_set = sets::Zonotope(Tensor({1.0}), Tensor({{0.1}})),
                           .t_final = 1.0};
    check(aux_says([&] { validate_options(MyAlgorithm{.tensor_order = 3}, p); },
                   "validate_options: alg 'mine': tensor_order=3 needs error_order and "
                   "intermediate_order.\n  Set both, e.g. error_order=10, intermediate_order=10, "
                   "or use tensor_order=2."),
          "a rule across options");
    check(aux_message([&] {
              validate_options(
                  MyAlgorithm{.tensor_order = 3, .error_order = 5, .intermediate_order = 5});
          }).empty(),
          "the rule holds with both set");
    check(aux_message([] { validate_options(ByNameOnly{}); }).empty(),
          "options matched by name only get no rule");
    check(aux_says([&] { validate_options(MyAlgorithm{.first = 2, .last = 1}, p); },
                   "validate_options: mine: first must not exceed last, got first=2, last=1.\n  "
                   "Use first <= last."),
          "the rule of one's own runs after the common ones");
}

/// A string choice: the choices with their descriptions and the closest one.
void a_string_choice() {
    check(aux_says(
              [] { validate_options(alg::ConformWhite{.constraints = "halfs"}); },
              "validate_options: alg 'white': constraints must be one of 'gen' (generators of the "
              "disturbance), 'half' (halfspaces), 'auto' (chosen by the dimension), got "
              "'halfs'. Did you mean 'half'?"),
          "a string choice");
}

/// The options by name: each kind of member converted, and each wrong kind refused in full.
void options_by_name_conversion_and_errors() {
    const std::string label = "Test: alg 'mixed'";
    // each kind of member set from its value; an integer is a number, a single value a list
    const Mixed m = from_options<Mixed>({{"flag", true},
                                         {"count", 3},
                                         {"step", 2},
                                         {"text", "b"},
                                         {"mode", "exact"},
                                         {"list", 7.0},
                                         {"pair", std::vector<double>{1.0, 2.0}},
                                         {"tensor", OptionValue::object(Tensor({1.0, 2.0}))}},
                                        label);
    check(m.flag && m.count == 3 && m.step == 2.0 && m.text == "b" && m.mode == Mixed::Mode::exact,
          "scalars, text and choice set");
    check(m.list == std::vector<double>{7.0} && m.pair[0] == 1.0 && m.pair[1] == 2.0,
          "a single value is a list of one, a list sets an array");
    check(test::close(m.tensor, {1.0, 2.0}), "an object of the member's type");
    const Mixed d = from_options<Mixed>({}, label);
    check(!d.flag && d.count == 1 && d.step == 0.5 && d.text == "a", "defaults without options");
    // each wrong kind, with what the member needs and what was given
    const auto says = [&](const Options &o, const std::string &expected) {
        return aux_says([&] { (void)from_options<Mixed>(o, label); }, expected);
    };
    check(says({{"flag", 1}}, "Test: alg 'mixed': the option 'flag' needs a bool, got a int"),
          "a bool");
    check(says({{"count", 1.5}}, "Test: alg 'mixed': the option 'count' needs an int, got a float"),
          "an int");
    check(says({{"step", "x"}}, "Test: alg 'mixed': the option 'step' needs a float, got a str"),
          "a float");
    check(says({{"text", 1}}, "Test: alg 'mixed': the option 'text' needs a str, got a int"),
          "a str");
    check(says({{"mode", 1}}, "Test: alg 'mixed': the option 'mode' needs a str, got a int"),
          "an enum by its text");
    // a choice not among the choices, with the closest one; a list of the wrong size or entry
    check(says({{"mode", "exakt"}},
               "Test: alg 'mixed': the option 'mode' is not 'exakt'; did you mean 'exact'? Use "
               "'fast', 'exact'"),
          "an unknown choice");
    check(says({{"pair", std::vector<double>{1.0}}},
               "Test: alg 'mixed': the option 'pair' needs a list of 2, got a list"),
          "an array of the wrong length");
    check(says({{"list", OptionValue::List{1.0, "x"}}},
               "Test: alg 'mixed': the option 'list' needs a float, got a str"),
          "an entry of a list");
    // an object of the library only of the member's own type
    check(
        says({{"tensor", 1.0}},
             "Test: alg 'mixed': the option 'tensor' needs an object of its own type, got a float"),
        "an object of another type");
    check(says({{"tensor", OptionValue::object(std::string("x"))}},
               "Test: alg 'mixed': the option 'tensor' needs an object of its own type, got a "
               "object"),
          "an object of the wrong type");
    check(says({{"cont", 1}}, "Test: alg 'mixed': unknown option 'cont'; did you mean 'count'?"),
          "an unknown name");
}


// ===========================================  MAIN  =========================================== //

int main() {
    the_messages_of_linear_reach();
    the_rules_across_options();
    a_string_choice();
    options_by_name_conversion_and_errors();
    return test::finish("option rules");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
