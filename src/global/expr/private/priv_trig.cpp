// priv_trig - the range of the sine and the cosine
//
// With m the middle of [lo, hi] and r its radius, g the function and g' its derivative, g is
// monotone where |g'(m)| >= r and the range is that of the end values. Else where |g(m)| >= r the
// box is on one arch, above or below zero: the end values again if the derivative at an end says
// so, else one end value and +-1. What is left, around an extremal point and near a zero, is g(m)
// +- r clamped to [-1, 1]. A bound of the box that is not finite gives NaN.
//
// See also: priv_trig.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_trig.h"

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <limits>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The function, or its derivative: cos and -sin, or sin and cos.
Tensor aux_value(const Tensor &x, bool cosine) { return cosine ? x.cos() : x.sin(); }

Tensor aux_slope(const Tensor &x, bool cosine) { return cosine ? x.sin().negative() : x.cos(); }

/// Whether x >= 0 and x <= 0 by element; false for NaN.
Tensor aux_non_negative(const Tensor &x) { return x.zeros_like().less_equal(x); }

Tensor aux_non_positive(const Tensor &x) { return x.less_equal(x.zeros_like()); }

/// The range on one arch: above zero the derivative falls, below zero it rises.
Range aux_arch(const Range &a, bool cosine, const Range &at_ends, const Range &middle) {
    const Tensor &gl = at_ends.lo, &gu = at_ends.hi;
    const Tensor dl = aux_slope(a.lo, cosine), du = aux_slope(a.hi, cosine);
    const Tensor one = gl.ones_like(), minus_one = one.negative();
    // above zero: falling from the left end, else rising to the right one, else up to 1
    const Tensor fall_l = aux_non_positive(dl), rise_u = aux_non_negative(du);
    const Tensor above_lo = Tensor::where(fall_l, gu, Tensor::where(rise_u, gl, gl.minimum(gu)));
    const Tensor above_hi = Tensor::where(fall_l, gl, Tensor::where(rise_u, gu, one));
    // below zero: rising from the left end, else falling to the right one, else down to -1
    const Tensor rise_l = aux_non_negative(dl), fall_u = aux_non_positive(du);
    const Tensor below_lo = Tensor::where(rise_l, gl, Tensor::where(fall_u, gu, minus_one));
    const Tensor below_hi = Tensor::where(rise_l, gu, Tensor::where(fall_u, gl, gl.maximum(gu)));
    // else the middle form, clamped
    const Tensor above = aux_non_negative(middle.lo), below = aux_non_positive(middle.hi);
    return {Tensor::where(above, above_lo, Tensor::where(below, below_lo, middle.lo.maximum(-1.0))),
            Tensor::where(above, above_hi, Tensor::where(below, below_hi, middle.hi.minimum(1.0)))};
}

/// The values at the ends where g is monotone, that is its derivative dm at the middle is at
/// least the radius r away from 0, else the range on one arch or around it.
Range aux_monotone(const Range &at_ends, const Range &arch, const Tensor &dm, const Tensor &r) {
    const Tensor rising = aux_non_negative(dm - r), falling = aux_non_positive(dm + r);
    return {Tensor::where(rising, at_ends.lo, Tensor::where(falling, at_ends.hi, arch.lo)),
            Tensor::where(rising, at_ends.hi, Tensor::where(falling, at_ends.lo, arch.hi))};
}

/// NaN in the elements whose box has a bound that is not finite.
Range aux_finite(const Range &a, const Range &values, const Tensor &nan) {
    const Tensor inf = a.lo.full_like(a.lo.shape(), std::numeric_limits<double>::infinity());
    const Tensor finite_lo = a.lo.abs().less(inf), finite_hi = a.hi.abs().less(inf);
    return {Tensor::where(finite_lo, Tensor::where(finite_hi, values.lo, nan), nan),
            Tensor::where(finite_lo, Tensor::where(finite_hi, values.hi, nan), nan)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Range priv_trig(const Range &a, bool cosine) {
    // 1. the middle and the radius
    const Tensor m = (a.lo + a.hi) * 0.5, r = (a.hi - m).maximum(m - a.lo);
    // 2. the function at the ends, and at the middle less and plus the radius
    const Range at_ends{aux_value(a.lo, cosine), aux_value(a.hi, cosine)};
    const Tensor gm = aux_value(m, cosine);
    // 3. the range on one arch or around it
    const Range arch = aux_arch(a, cosine, at_ends, {gm - r, gm + r});
    // 4. monotone where the derivative keeps its sign
    const Range range = aux_monotone(at_ends, arch, aux_slope(m, cosine), r);
    // 5. NaN for a bound that is not finite
    return aux_finite(a, range, at_ends.lo + at_ends.hi);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
