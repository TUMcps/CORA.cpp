// intersect - the intersection of two intervals
//
// The bounds are [max(inf, inf2), min(sup, sup2)]. Intervals whose gap is at most the machine
// epsilon of the data type still meet, and the bounds are ordered. Otherwise the intersection is
// the empty interval; so it is if an operand is empty. In a batch every member must meet or none
// (Error::not_supported).
//
// Syntax:
//           R = I.intersect(I2);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the intersection, an interval with bounds (batch..., elem...), or the empty
//             interval
//
// See also: unite, contains, is_intersecting

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_empty.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>
#include <utility>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::intersect are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "intersect: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

/// The bounds of the meet of two nonempty intervals, or nothing if they are apart (by more than
/// eps); a batch whose members partly meet fails, checks or not, as the algorithm cannot go on.
std::optional<std::pair<Tensor, Tensor>> aux_meet_bounds(const Interval &I1, const Interval &I2) {
    const Tensor lb = I1.inf().maximum(I2.inf()), ub = I1.sup().minimum(I2.sup());
    const double kEps = machine_eps(I1.inf().dtype());
    // 1 where a member's intervals meet, 0 where they are apart by more than eps
    const Tensor close = (lb - ub).less_equal(lb.full_like(lb.shape(), kEps));
    const Tensor meet = I1.elem_rank() == 1 ? close.all(-1) : close.all(-1).all(-1);
    if (meet.max().item() == 0) {
        return std::nullopt;
    }
    if (!(meet.min().item() != 0)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("intersect: the members of a batch must all meet or all be disjoint"));
    }
    return std::make_pair(lb, ub);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::intersect(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. an empty operand
    if (is_empty() || I2.is_empty()) {
        return priv_empty(is_empty() ? *this : I2);
    }
    // 2. the bounds of the meet, if the intervals meet
    const auto bounds = aux_meet_bounds(*this, I2);
    // 3. apart
    if (!bounds) {
        return priv_empty(*this);
    }
    // 4. the intersection
    return {bounds->first.minimum(bounds->second), bounds->first.maximum(bounds->second),
            elem_rank_, empty_.either(I2.empty_)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
