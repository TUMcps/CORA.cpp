// test_input_checks - the guard of the input checks: what is evaluated with the checks on and off

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the guard and the macros of the input checks (#388, #394)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "testing.h"

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

int evaluated = 0; // how often a condition or a refusal was computed

bool costly(bool value) {
    ++evaluated;
    return value;
}

std::optional<std::pair<Error::Id, std::string>> refusal(bool refuse) {
    ++evaluated;
    if (!refuse) return std::nullopt;
    return std::pair{Error::wrong_value, std::string("refused")};
}

/// An operation with several checks, a refusal, and a hand-over, as the library writes them.
void operation(bool condition, bool refuse) {
    detail::InputChecks checks; // ---
    CORA_CHECK(costly(condition), Error::wrong_value, [] { return std::string("first"); });
    CORA_CHECK(costly(true), Error::dimension_mismatch, [] { return std::string("second"); });
    CORA_CHECK_REFUSAL(refusal(refuse));
    // end of input checks ---
}

void a_check_evaluates_only_with_the_checks_on() {
    evaluated = 0;
    operation(true, false);
    check(evaluated == 3, "the checks on: both conditions and the refusal are evaluated");
    check(test::raises([] { operation(false, false); }, Error::wrong_value),
          "a false condition raises");
    check(test::raises([] { operation(true, true); }, Error::wrong_value), "a refusal raises");
    evaluated = 0;
    {
        ChecksScope off(false);
        operation(false, true);
    }
    check(evaluated == 0, "the checks off: no condition and no refusal is evaluated");
}

void a_nested_operation_does_not_check() {
    evaluated = 0;
    detail::InputChecks checks; // ---
    check(checks.on(), "the outermost operation checks");
    // end of input checks ---

    operation(false, true);
    check(evaluated == 0, "a nested operation evaluates nothing, and raises nothing");
}

void handing_over_makes_the_next_operation_outermost() {
    detail::InputChecks checks; // ---
    checks.hand_over();
    check(!checks.on(), "a handed-over guard does not check");
    // end of input checks ---

    check(test::raises([] { operation(false, false); }, Error::wrong_value),
          "the operation called next is outermost, so it checks");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    a_check_evaluates_only_with_the_checks_on();
    a_nested_operation_does_not_check();
    handing_over_makes_the_next_operation_outermost();
    return test::finish("input checks");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
