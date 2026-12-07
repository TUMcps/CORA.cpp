// test_input_checks - the guard of the input checks: what is evaluated with the checks on and off

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the guard and the macros of the input checks (#388, #394)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

int evaluated = 0; // how often a condition or a helper ran

bool costly(bool value) {
    ++evaluated;
    return value;
}

/// Raises if the first condition is false, then if the second (always true) is false.
void aux_check_conditions(bool condition) {
    if (!costly(condition)) {
        CORA_FAIL(Error::wrong_value, std::string("first"));
    }
    if (!costly(true)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("second"));
    }
}

/// Raises if the operands are refused.
void aux_check_operands(bool refuse) {
    ++evaluated;
    if (!refuse) {
        return;
    }
    CORA_FAIL(Error::wrong_value, std::string("refused"));
}

/// An operation with two checking helpers, as the library writes them.
void operation(bool condition, bool refuse) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_conditions(condition);
    }

    if (checks.on()) {
        aux_check_operands(refuse);
    }
}

void a_check_evaluates_only_with_the_checks_on() {
    evaluated = 0;
    operation(true, false);
    check(evaluated == 3, "the checks on: both conditions and the helper run");
    check(test::raises([] { operation(false, false); }, Error::wrong_value),
          "a false condition raises");
    check(test::raises([] { operation(true, true); }, Error::wrong_value), "a helper raises");
    evaluated = 0;
    {
        ChecksScope off(false);
        operation(false, true);
    }
    check(evaluated == 0, "the checks off: no condition and no helper runs");
}

void a_nested_operation_does_not_check() {
    evaluated = 0;
    // check inputs
    InputChecks checks;
    check(checks.on(), "the outermost operation checks");

    operation(false, true);
    check(evaluated == 0, "a nested operation evaluates nothing, and raises nothing");
}

void handing_over_makes_the_next_operation_outermost() {
    // check inputs
    InputChecks checks;
    checks.hand_over();
    check(!checks.on(), "a handed-over guard does not check");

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
