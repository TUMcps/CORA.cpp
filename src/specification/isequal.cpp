// isequal - whether two specifications, or two lists of them, are equal
//
// Two specifications are equal if they have the same type, both or neither a time window, the same
// window up to tol, the same locations and equal sets (cora::sets::isequal with tol). Two logic
// specifications are equal if their formulas are, and their windows and locations are the same
// (without tol). A custom predicate cannot be compared (Error::not_supported). Two lists are equal
// if they have the same length and every specification of the first has its own equal one in the
// second, in any order.
//
// Syntax:
//           res = spec1.isequal(spec2);
//           res = spec1.isequal(spec2, tol);
//           res = isequal(specs1, specs2);
//           res = isequal(specs1, specs2, tol);
//
// Inputs:
//           spec1 - a specification
//           spec2 - a specification
//           specs1 - a list of specifications
//           specs2 - a list of specifications
//           tol - tolerance of the times and the sets, nonnegative; default: the repository
//             tolerance
//
// Outputs:
//           res - whether they are equal
//
// See also: project

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/isequal.m
// CORA: specification/@specification/eq.m
// CORA: specification/@specification/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/registry.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/specification/specification.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the tolerance is negative, or a predicate is to be compared.
void aux_check_inputs(const Tol &tol, SpecType type, SpecType other) {
    check_tol(tol, "isequal");
    if (!(type != SpecType::custom && other != SpecType::custom)) {
        CORA_FAIL(Error::not_supported,
                  std::string("isequal: custom predicates cannot be compared"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Specification::isequal(const Specification &other, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, type_, other.type());
    }

    // 1. logic: the same formula, time window and locations
    if (type_ == SpecType::logic && other.type_ == SpecType::logic) {
        return formula_->isequal(*other.formula_) && time_ == other.time_ &&
               locations_ == other.locations_;
    }

    // 2. the sets check their operands
    checks.hand_over();
    // 3. the same type, and both with or without a time window
    if (type_ != other.type_ || time_.has_value() != other.time_.has_value()) {
        return false;
    }
    // 4. the same time window
    if (time_ && !(within_tol(time_->first, other.time_->first, tol) &&
                   within_tol(time_->second, other.time_->second, tol))) {
        return false;
    }
    // 5. the same locations
    if (locations_ != other.locations_) {
        return false;
    }
    // 6. the same set
    return cora::sets::isequal(set_->get(), other.set_->get(), tol);
}

bool isequal(const std::vector<Specification> &specs1, const std::vector<Specification> &specs2,
             Tol tol) {
    // check inputs
    InputChecks checks;

    // 1. each pair checks its own operands
    checks.hand_over();
    // 2. lists of different length differ
    if (specs1.size() != specs2.size()) {
        return false;
    }
    // 3. which specifications of the second list are matched
    std::vector<bool> matched(specs2.size(), false);
    // 4. every specification of the first list has a match of its own in the second
    for (const Specification &spec : specs1) {
        bool found = false;
        for (std::size_t j = 0; j < specs2.size() && !found; ++j) {
            if (!matched[j] && spec.isequal(specs2[j], tol)) {
                matched[j] = found = true;
            }
        }
        if (!found) {
            return false;
        }
    }
    // 5. all matched
    return true;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
