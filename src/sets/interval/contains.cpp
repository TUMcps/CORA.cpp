// contains - whether points lie in an interval
//
// A point is contained if every coordinate lies between the bounds: inf <= p <= sup, decided
// exactly. A given tol is a distance in the max norm:
// inf - tol <= p <= sup + tol (within_distance). Of a matrix tol is no distance: a bound and an
// entry also agree relative to the smaller magnitude.
// An empty member holds no point.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           mask = I.contains(p);
//           mask = I.contains(p, tol);
//           mask = I.contains(p, method);
//           mask = I.contains(p, method, tol);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           p - the points, of the shape of the elements: (..., n) for an interval, (..., r, c) for
//             an interval matrix; another element shape is Error::dimension_mismatch
//           method - how containment is decided; any other string is Error::wrong_value:
//             "exact" (default)   decided exactly
//             "approx"            the same as "exact": the interval has one algorithm
//           tol - how far a point may lie outside, max norm; optional, default 0
//
// Outputs:
//           mask - one flag per member of the batch of intervals and points (batch...)
//
// See also: is_intersecting, Specification::check

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@interval/contains_.m
// CORA: matrixSet/@intervalMatrix/contains.m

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
#include "sets/interval/private/priv_broadcastable.h"
#include "sets/interval/private/priv_present.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a bound and an entry lie at most tol apart; those of a matrix also agree relative to
/// the smaller magnitude (tol is no distance there).
Tensor aux_agree(const Tensor &a, const Tensor &b, double tol, bool matrix) {
    return matrix ? within_tol(a, b, tol) : within_distance(a, b, tol);
}

/// 1 where the lower bound lo is below x + tol, or lo and x agree up to tol.
Tensor aux_above(const Tensor &lo, const Tensor &x, double tol, bool matrix) {
    return lo.less(x + tol).maximum(aux_agree(lo, x, tol, matrix));
}

/// 1 where the upper bound hi is above x - tol, or hi and x agree up to tol.
Tensor aux_under(const Tensor &hi, const Tensor &x, double tol, bool matrix) {
    return (x - tol).less(hi).maximum(aux_agree(hi, x, tol, matrix));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::contains are wrong.
void aux_check_inputs(const Interval &self, const Tol &tol_arg, const Tensor &inf,
                      const Tensor &p) {
    check_tol(tol_arg, inf.dtype());
    // a point of an interval, or a matrix of an interval matrix
    if (!(priv_fits_elements(p, self))) {
        CORA_FAIL(Error::dimension_mismatch, "the point must have the shape " +
                                                 shape_text(self.elem_shape()) +
                                                 " of the elements, got " + shape_text(p.shape()));
    }
}

/// Raises if the method of contains is unknown, or the tolerance is negative.
void aux_check_method(const std::string &method, const Tol &tol, DType dtype) {
    if (!(method == "exact" || method == "approx")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact' or 'approx', got '" + method + "'");
    }
    check_tol(tol, dtype);
}

/// Raises if the inputs of Interval::contains with a method are wrong: the method and the points.
void aux_check_inputs(const Interval &self, const std::string &method, const Tol &tol,
                      const Tensor &inf, const Tensor &p) {
    aux_check_method(method, tol, inf.dtype());
    aux_check_inputs(self, tol, inf, p);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Interval::contains(const Tensor &points, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, inf_, flattened(points));
    }

    // 1. points with the axes of the elements
    const Tensor p = flattened(points);

    // 2. the tolerance, of finite data only; a point is held exactly unless the caller says else
    const Tol given = tol_arg || current_tolerance() ? tol_arg : Tol(0.0);
    const double tol = priv_finite_tol(given, inf_.dtype(), *this, p);

    // 3. the bounds and the points broadcast to one shape (a batch of intervals, or of points)
    const Tensor zero = p.zeros_like() + inf_.zeros_like();
    // 4. the points
    const Tensor x = p + zero;
    // 5. coordinate by coordinate: inf - tol <= x <= sup + tol
    const bool matrix = elem_rank() == 2;
    const Tensor inside =
        aux_above(inf_ + zero, x, tol, matrix).minimum(aux_under(sup_ + zero, x, tol, matrix));
    // 6. the mask
    return Mask(priv_all_entries(inside, *this).minimum(priv_present(*this)));
}

Mask Interval::contains(const Tensor &points, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, tol, inf_, flattened(points));
    }

    // 1. points with the axes of the elements
    const Tensor p = flattened(points);

    // 2. via the tolerance
    return contains(p, tol);
}

Mask Interval::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
