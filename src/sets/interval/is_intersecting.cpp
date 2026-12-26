// is_intersecting - whether an interval meets another interval or a point
//
// Two intervals meet if in every coordinate the bounds overlap, up to the distance tol
// (within_distance). An empty member meets nothing. A point meets an interval if it is inside.
// Every entry of an interval matrix counts. Both methods decide exactly. Data that is not finite is
// refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           mask = I.is_intersecting(I2);
//           mask = I.is_intersecting(I2, tol);
//           mask = I.is_intersecting(I2, method);
//           mask = I.is_intersecting(I2, method, tol);
//           mask = I.is_intersecting(p, method, tol);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           I2 - an interval of the dimension of I (Error::dimension_mismatch otherwise)
//           p - a point (..., n) of the dimension of I, an interval only
//             (Error::dimension_mismatch)
//           method - how the test is decided (optional); any other string is Error::wrong_value:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the interval has one algorithm
//           tol - how far apart the bounds may be; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           mask - for each member of the batch whether it meets I2 or p (batch...)
//
// See also: contains, intersect

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@interval/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/interval/private/priv_present.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 1 where a <= b, or a and b agree up to tol.
Tensor aux_below(const Tensor &a, const Tensor &b, double tol) {
    return a.less_equal(b).maximum(within_distance(a, b, tol));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::is_intersecting are wrong.
void aux_check_inputs(const Interval &self, const Tol &tol_arg, const Tensor &inf,
                      const Interval &I2) {
    check_tol(tol_arg, inf.dtype());
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

/// Raises if the inputs of Interval::is_intersecting are wrong.
void aux_check_inputs(const Interval &self, const Tol &tol_arg, const Tensor &inf, int elem_rank,
                      const Tensor &p) {
    check_tol(tol_arg, inf.dtype());
    if (!(elem_rank == 1 && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector of the dimension " + std::to_string(self.dim()) +
                      " of the interval, got the shape " + shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Interval::is_intersecting(const Interval &I2, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, inf_, I2);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, inf_.dtype(), *this, I2);

    // 2. the lower bound of the interval that starts first lies below the upper bound of the other
    const Tensor first = aux_below(inf_, I2.inf(), tol);
    // 3. whether they meet
    const Tensor meet =
        Tensor::where(first, aux_below(I2.inf(), sup_, tol), aux_below(inf_, I2.sup(), tol));
    // 4. an empty member meets nothing
    return Mask(
        priv_all_entries(meet, *this).minimum(priv_present(*this)).minimum(priv_present(I2)));
}

Mask Interval::is_intersecting(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, inf_, elem_rank_, p);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, inf_.dtype(), *this, p);

    // 2. a point meets if contained
    return contains(p, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
