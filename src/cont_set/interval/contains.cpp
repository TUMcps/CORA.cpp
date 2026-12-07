// contains - point containment in a box, as CORA's interval.contains
//
// Syntax:
//           res = I.contains(p);
//           res = I.contains(p, tol);
//           res = I.contains(p, method);
//           res = I.contains(p, method, tol);
//
// Inputs:
//           p - point (..., n), or a matrix (..., r, c) of an interval matrix
//           method - 'exact' or 'approx' (CORA's; a box answers both exactly)
//           tol - how far p may lie outside, per coordinate; default: the repository tolerance
//
// Outputs:
//           res - true if inf - tol <= p <= sup + tol, false for an empty member (a mask)
//
// See also: Specification::check

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@interval/contains_.m
// CORA: matrixSet/@intervalMatrix/contains.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 1 where the lower bound lo is below x + tol, or lo and x agree up to tol.
Tensor aux_above(const Tensor &lo, const Tensor &x, double tol) {
    return lo.less(x + tol).maximum(within_tol(lo, x, tol));
}

/// 1 where the upper bound hi is above x - tol, or hi and x agree up to tol.
Tensor aux_under(const Tensor &hi, const Tensor &x, double tol) {
    return (x - tol).less(hi).maximum(within_tol(hi, x, tol));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::contains are wrong.
void aux_check_inputs(const Interval &self, const Tol &tol_arg, const Tensor &inf,
                      const Tensor &p) {
    check_tol(tol_arg, inf.dtype(), "contains");
    // a point of a box, or a matrix of an interval matrix
    if (!(priv_fits_elements(p, self))) {
        CORA_FAIL(Error::dimension_mismatch, "contains: the point must have the shape " +
                                                 shape_text(self.elem_shape()) +
                                                 " of the elements, got " + shape_text(p.shape()));
    }
}

/// Raises if the method of contains is unknown, or the tolerance is negative.
void aux_check_method(const std::string &method, const Tol &tol, DType dtype) {
    if (!(method == "exact" || method == "approx")) {
        CORA_FAIL(Error::wrong_value,
                  "contains: the method must be 'exact' or 'approx', got '" + method + "'");
    }
    check_tol(tol, dtype, "contains");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Interval::contains(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, inf_, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. the bounds and the points broadcast to one shape (a batch of boxes, or of points)
    const Tensor zero = p.zeros_like() + inf_.zeros_like();
    // 3. the points
    const Tensor x = p + zero;
    // 4. coordinate by coordinate as CORA's interval.contains_: inf - tol <= x <= sup + tol
    const Tensor inside = aux_above(inf_ + zero, x, tol).minimum(aux_under(sup_ + zero, x, tol));
    // 5. the mask
    return Mask(priv_all_entries(inside, *this).minimum(priv_present(*this)));
}

Mask Interval::contains(const Tensor &p, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_method(method, tol, inf_.dtype());
    }

    // 1. via the tolerance
    return contains(p, resolve_tol(tol, inf_.dtype()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
