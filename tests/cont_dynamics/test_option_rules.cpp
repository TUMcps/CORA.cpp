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

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/conform_white.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdio>
#include <functional>
#include <string>
#include <tuple>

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

} // namespace


/// A limit, the bound by the problem and an unknown option by name, in LinearSys.reach.
void the_messages_of_linear_reach() {
    const LinearSys sys(Tensor({{-1.0}}));
    const ReachProblem<> p{.initial_set = sets::Zonotope(Tensor({1.0}), Tensor({{0.1}})),
                           .t_final = 1.2};
    check(aux_says([&] { (void)sys.reach(p, alg::Standard{.time_step = 0}); },
                   "LinearSys.reach(\"standard\"): time_step must be positive and finite, got 0; "
                   "e.g. alg::Standard{.time_step = 0.01}"),
          "a limit");
    check(aux_says([&] { (void)sys.reach(p, alg::Standard{.time_step = 2.0}); },
                   "LinearSys.reach(\"standard\"): time_step must be positive and at most t_final "
                   "(1.2), got 2.\n  Use a smaller time_step, e.g. time_step=0.01, or a larger "
                   "t_final."),
          "the bound by the problem");
    check(aux_says([&] { (void)sys.reach(p, "standard", {{"time_stp", 0.1}}); },
                   "LinearSys.reach: alg 'standard': unknown option 'time_stp' (did you mean "
                   "'time_step'?)"),
          "an unknown option by name");
}

/// A rule across the common options, matched by kind, and the rule of one's own.
void the_rules_across_options() {
    const ReachProblem<> p{.initial_set = sets::Zonotope(Tensor({1.0}), Tensor({{0.1}})),
                           .t_final = 1.0};
    check(
        aux_says([&] { validate_options(MyAlgorithm{.tensor_order = 3}, p, "NonlinearSys.reach"); },
                 "NonlinearSys.reach(\"mine\"): tensor_order=3 needs error_order and "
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
    check(aux_says(
              [&] { validate_options(MyAlgorithm{.first = 2, .last = 1}, p, "LinearSys.reach"); },
              "mine: first must not exceed last, got first=2, last=1.\n  Use first <= last."),
          "the rule of one's own runs after the common ones");
}

/// A string choice: the choices with their descriptions and the closest one.
void a_string_choice() {
    check(aux_says([] { validate_options(alg::ConformWhite{.constraints = "halfs"}); },
                   "ConformWhite: constraints must be one of 'gen' (generators of the "
                   "disturbance), 'half' (halfspaces), 'auto' (chosen by the dimension), got "
                   "'halfs'. Did you mean 'half'?"),
          "a string choice");
}


// ===========================================  MAIN  =========================================== //

int main() {
    the_messages_of_linear_reach();
    the_rules_across_options();
    a_string_choice();
    return test::finish("option rules");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
