// atan2 - the four-quadrant arctangent of two intervals, elementwise
//
// I holds the ordinates y and I2 the abscissae x. Where the rectangle y in I, x in I2 does not meet
// the branch cut (x < 0, y = 0) of atan2, that is where x > 0 everywhere, or y > 0 everywhere, or y
// < 0 everywhere, the result is the hull of atan2(y, x) at the four corners. Otherwise the result
// is [-pi, pi], with pi rounded up. As in CORALean, a corner is atan(y / x) for x > 0, else pi / 2
// - atan(x / y) for y > 0 and -pi / 2 - atan(x / y) for y < 0.
//
// Syntax:
//           R = I.atan2(I2);
//
// Inputs:
//           I - the ordinates y: an interval with bounds (batch..., elem...)
//           I2 - the abscissae x: an interval with the same bound shape as I; otherwise the
//             function raises Error::dimension_mismatch
//
// Outputs:
//           R - the interval of atan2(y, x) with bounds (batch..., elem...)
//
// See also: atan, Tensor::atan2

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Sebastian Mair
// CORA: contSet/@interval/atan2.m
// CORALean: ContSet/Interval/Float/Operations/Atan2.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// atan2(y, x) off the branch cut, by the half-plane that holds the point; 0 on the cut.
Tensor aux_angle(const Tensor &y, const Tensor &x) {
    const Tensor zero = x.zeros_like(), one = x.ones_like(), half_pi = zero.acos();
    const Tensor right = x.greater(zero), upper = y.greater(zero), lower = y.less(zero);
    // the divisors, 1 where another case is taken
    const Tensor by_x = y.divide(Tensor::where(right, x, one)).atan();
    const Tensor by_y = x.divide(Tensor::where(upper, y, Tensor::where(lower, y, one))).atan();
    return Tensor::where(
        right, by_x,
        Tensor::where(upper, half_pi - by_y, Tensor::where(lower, -half_pi - by_y, zero)));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::atan2 are wrong.
void aux_check_inputs(const Interval &I2, const Tensor &inf) {
    if (!(I2.inf().shape() == inf.shape())) {
        CORA_FAIL(Error::dimension_mismatch, "the intervals must have one shape, got the bounds " +
                                                 shape_text(inf.shape()) + " and " +
                                                 shape_text(I2.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::atan2(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I2, inf_);
    }

    // 1. the angles at two corners
    const Tensor r1 = aux_angle(inf_, I2.inf()), r2 = aux_angle(inf_, I2.sup());
    // 2. and at the other two
    const Tensor r3 = aux_angle(sup_, I2.inf()), r4 = aux_angle(sup_, I2.sup());
    // 3. the corner hull is an enclosure only where the interval misses the branch cut
    const Tensor zero = inf_.zeros_like();
    // 4. where the interval misses the cut
    const Tensor off_cut = I2.inf().greater(zero).add(inf_.greater(zero)).add(sup_.less(zero));
    // 5. pi rounded up: twice acos(0), widened by a few ulp
    const double kUp = 2.0 * (1.0 + 4 * machine_eps(inf_.dtype()));
    // 6. pi rounded up
    const Tensor pi = zero.acos() * kUp;
    // 7. the bounds
    return with(Tensor::where(off_cut, r1.minimum(r2).minimum(r3.minimum(r4)), -pi),
                Tensor::where(off_cut, r1.maximum(r2).maximum(r3.maximum(r4)), pi));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
