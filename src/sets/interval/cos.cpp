// cos - the cosine of an interval, elementwise
//
// The extremes of the cosine are found per entry. maxcos(a, b) shifts [a, b] by the multiple of 2
// pi that puts a in (-2 pi, 0], gives 1 if the shifted upper end is positive, and else the larger
// cosine of the two ends. The bounds are [-maxcos(inf - pi, sup - pi), maxcos(inf, sup)]. The
// multiples of 2 pi are computed in floating point and nothing rounds outward.
//
// Syntax:
//           R = I.cos();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of cos(x) with bounds (batch..., elem...)
//
// See also: cosh, exp
//
// References:
//    [1] M. Althoff, D. Grebenyuk. "Implementation of interval arithmetic in CORA 2016", ARCH16.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Dmitry Grebenyuk, Adrian Kulmburg
// CORA: contSet/@interval/cos.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kPi = 3.14159265358979323846;

/// Beyond this magnitude the periods taken off in double are off by too much: at 2^32 by 1e-7.
constexpr double kPeriodRange = 0x1p32;

/// The maximum of the cosine on [lb, ub]; 1 beyond kPeriodRange.
Tensor aux_max_cos(const Tensor &lb, const Tensor &ub) {
    const Tensor k = (lb / (2 * kPi)).ceil();
    const Tensor a = lb - k * (2 * kPi), b = ub - k * (2 * kPi);
    const Tensor largest = lb.abs().maximum(ub.abs());
    const Tensor far = largest.greater(largest.full_like(largest.shape(), kPeriodRange));
    return Tensor::where(far, largest.ones_like(), b.sign().maximum(a.cos().maximum(b.cos())));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::cos() const {
    // check inputs
    InputChecks checks;

    // 1. from the extremes of the cosine
    return with(aux_max_cos(inf_ - kPi, sup_ - kPi).negative(), aux_max_cos(inf_, sup_));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
