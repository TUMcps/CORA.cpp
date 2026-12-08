// specification - the constructors and accessors of a specification, checked
//
// A specification is a set with a kind (safe, unsafe or invariant), a predicate (custom) or a
// formula (logic), and optionally a time window and locations. The constructors check nothing about
// the set; the window and the locations are checked (Error::wrong_input_in_constructor: t0 and t1
// finite with t0 <= t1, locations nonnegative, a custom predicate given). set() of a custom or
// logic specification and formula() of another type are Error::wrong_value.
//
// Syntax:
//           Specification spec = Specification::safe_set(S);
//           Specification spec = Specification::unsafe_set(S);
//           Specification spec = Specification::invariant(S);
//           Specification spec = Specification::custom(holds);
//           Specification spec = Specification::logic(formula);
//           Specification timed = spec.with_time(t0, t1);
//           Specification placed = spec.with_locations(locations);
//           const Set &S = spec.set();
//           const Stl &formula = spec.formula();
//
// Inputs:
//           S - the set of the specification: the reachable sets must lie in it, avoid it or meet
//             it
//           holds - a predicate on a set, true where the specification holds
//           formula - a formula of signal temporal logic
//           spec - a specification
//           t0 - start of the window, finite
//           t1 - end of the window, finite, t0 <= t1
//           locations - the locations (0-based) in which the specification is active
//
// Outputs:
//           spec - the specification
//           timed - the same specification, active in [t0, t1]
//           placed - the same specification, active in the locations
//           S - the set of a safe, unsafe or invariant specification
//           formula - the formula of a logic specification
//
// See also: check, with_time, with_locations

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/specification.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/specification.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Specification::with_time are wrong.
void aux_check_inputs(double t0, double t1) {
    if (!(std::isfinite(t0) && std::isfinite(t1) && t0 <= t1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "with_time: the window [t0, t1] needs finite t0 <= t1, got [" +
                      std::to_string(t0) + ", " + std::to_string(t1) + "]");
    }
}

/// Raises if the inputs of Specification::with_locations are wrong.
void aux_check_inputs(const std::vector<int64_t> &locations) {
    for (const int64_t l : locations) {
        if (!(l >= 0)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "with_locations: locations are 0-based and nonnegative, got " +
                          std::to_string(l));
        }
    }
}

/// Raises if the inputs of Specification::custom are wrong.
void aux_check_inputs(const std::function<bool(const ContSet &)> &holds) {
    if (!(static_cast<bool>(holds))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("custom: give the predicate on the set"));
    }
}

/// Raises if the inputs of Specification::formula are wrong.
void aux_check_inputs(const std::optional<Stl> &formula) {
    if (!(formula.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("formula: only a logic specification has a formula"));
    }
}

/// Raises if the inputs of Specification::set are wrong.
void aux_check_inputs(const std::optional<Set> &set) {
    if (!(set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("set: a custom or logic specification has no set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The constructors --------------------------------------------------------------------------------

Specification Specification::safe_set(const Set &S) {
    // check inputs
    InputChecks checks;

    // 1. the safe set
    return {SpecType::safe_set, S};
}

Specification Specification::unsafe_set(const Set &S) {
    // check inputs
    InputChecks checks;

    // 1. the unsafe set
    return {SpecType::unsafe_set, S};
}

Specification Specification::invariant(const Set &S) {
    // check inputs
    InputChecks checks;

    // 1. the invariant
    return {SpecType::invariant, S};
}

// the window and the locations
Specification Specification::with_time(double t0, double t1) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(t0, t1);
    }

    // 1. a copy of the specification
    Specification out = *this;
    // 2. with the window
    out.time_ = TimeSpan{t0, t1};
    // 3. specification with window
    return out;
}

Specification Specification::with_locations(std::vector<int64_t> locations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(locations);
    }

    // 1. a copy of the specification
    Specification out = *this;
    // 2. with the locations
    out.locations_ = std::move(locations);
    // 3. specification with locations
    return out;
}

// custom predicates and logic formulas have no set
Specification Specification::custom(std::function<bool(const ContSet &)> holds) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(holds);
    }

    // 1. the predicate on the set
    return {SpecType::custom, std::nullopt, std::move(holds)};
}

Specification Specification::logic(const Stl &formula) {
    // check inputs
    InputChecks checks;

    // 1. the formula is all it holds
    return {SpecType::logic, formula};
}

const Stl &Specification::formula() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(formula_);
    }

    // 1. the formula
    return *formula_;
}

// the set of a set specification
const Set &Specification::set() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(set_);
    }

    // 1. the set
    return *set_;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
