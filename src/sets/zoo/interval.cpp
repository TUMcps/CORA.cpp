// interval - the range of a zoo
//
// The range of every member by its own method, a Taylor model by "int", "bnb", "bnbAdv" or
// "linQuad", and their intersection. All members enclose the same values, so their ranges meet;
// where the rounding of two ranges of one number separates them, the result is the gap between
// them.
//
// Syntax:
//           I = Z.interval();
//
// Inputs:
//           Z - the zoo of a value
//
// Outputs:
//           I - an interval of dimension 1; (-Inf, Inf) if Z has no members
//
// Guarantee: outer
//
// See also: from_interval, Taylm::interval

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zoo/zoo.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <variant>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using cora::detail::meet;
using cora::detail::ScalarInterval;

/// The range of the member by its method.
ScalarInterval aux_range(const Zoo::Member &m, double eps) {
    // the interval, or the model by the name between the parentheses
    const std::size_t open = m.method.find('(');
    const Interval I = open == std::string::npos
                           ? std::get<Interval>(m.object)
                           : std::get<Taylm>(m.object).interval(
                                 m.method.substr(open + 1, m.method.size() - open - 2), eps);
    return {I.inf().data()[0], I.sup().data()[0]};
}

/// The interval [r] of dimension 1.
CORA_FROM_NUMBERS Interval aux_interval(const Zoo &Z, const ScalarInterval &r) {
    for (const Zoo::Member &m : Z.members()) {
        if (const auto *I = std::get_if<Interval>(&m.object)) {
            return {Tensor::like(I->inf(), {r.lo}, {1}), Tensor::like(I->inf(), {r.hi}, {1})};
        }
    }
    return {Tensor::from_data({r.lo}, {1}), Tensor::from_data({r.hi}, {1})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Zoo::interval() const {
    // check inputs
    InputChecks checks;

    // 1. the whole line
    ScalarInterval range = ScalarInterval::whole();
    // 2. cut by the range of every member
    for (const Member &m : members_) {
        range = meet(range, aux_range(m, eps_));
    }
    // 3. two ranges of one number that rounding separates: the gap between them
    const ScalarInterval r = {std::min(range.lo, range.hi), std::max(range.lo, range.hi)};
    // 4. the interval, on the backend of the interval member if there is one
    return aux_interval(*this, r);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
