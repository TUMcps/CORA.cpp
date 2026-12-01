// specification - the constructors of a specification, as CORA's specification(set, type)
//
// Syntax:
//           Specification::safe_set(S);   Specification::unsafe_set(S);   spec.with_time(t0, t1);
//
// Inputs:
//           S - the set: to lie in (safe), to avoid (unsafe), or to meet (invariant)
//           holds - a predicate on the set, true where the specification holds
//
// Outputs:
//           spec - the specification
//
// See also: check, with_time, with_locations

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/specification.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/specification.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Specification::with_time are wrong.
void aux_check_inputs(double t0, double t1) {
    if (!(std::isfinite(t0) && std::isfinite(t1) && t0 <= t1))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "with_time: the window [t0, t1] needs finite t0 <= t1, got [" +
                      std::to_string(t0) + ", " + std::to_string(t1) + "]");
}

/// Raises if the inputs of Specification::with_locations are wrong.
void aux_check_inputs(const std::vector<int64_t> &locations) {
    for (const int64_t l : locations)
        if (!(l >= 0))
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "with_locations: locations are 0-based and nonnegative, got " +
                          std::to_string(l));
}

/// Raises if the inputs of Specification::custom are wrong.
void aux_check_inputs(const std::function<bool(const ContSet &)> &holds) {
    if (!(static_cast<bool>(holds)))
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("custom: give the predicate on the set"));
}

/// Raises if the inputs of Specification::formula are wrong.
void aux_check_inputs(const std::optional<Stl> &formula) {
    if (!(formula.has_value()))
        CORA_FAIL(Error::wrong_value,
                  std::string("formula: only a logic specification has a formula"));
}

/// Raises if the inputs of Specification::set are wrong.
void aux_check_inputs(const std::optional<Set> &set) {
    if (!(set.has_value()))
        CORA_FAIL(Error::wrong_value,
                  std::string("set: a custom or logic specification has no set"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The constructors --------------------------------------------------------------------------------

Specification Specification::safe_set(const Set &S) {
    // check inputs
    InputChecks checks;

    return {SpecType::safe_set, S};
}

Specification Specification::unsafe_set(const Set &S) {
    // check inputs
    InputChecks checks;

    return {SpecType::unsafe_set, S};
}

Specification Specification::invariant(const Set &S) {
    // check inputs
    InputChecks checks;

    return {SpecType::invariant, S};
}

// the window and the locations
Specification Specification::with_time(double t0, double t1) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(t0, t1);

    // the same specification with the window
    Specification out = *this;
    out.time_ = TimeSpan{t0, t1};
    return out;
}

Specification Specification::with_locations(std::vector<int64_t> locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(locations);

    // the same specification with the locations
    Specification out = *this;
    out.locations_ = std::move(locations);
    return out;
}

// custom predicates and logic formulas have no set
Specification Specification::custom(std::function<bool(const ContSet &)> holds) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(holds);

    return {SpecType::custom, std::nullopt, std::move(holds)};
}

Specification Specification::logic(const Stl &formula) {
    // check inputs
    InputChecks checks;

    // the formula is all it holds
    return {SpecType::logic, formula};
}

const Stl &Specification::formula() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(formula_);

    return *formula_;
}

// the set of a set specification
const Set &Specification::set() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(set_);

    return *set_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
