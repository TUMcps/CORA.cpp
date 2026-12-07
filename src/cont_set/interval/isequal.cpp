// isequal - whether two boxes are equal, as CORA's interval.isequal
//
// False for boxes of different shape; for a batch, true if every member is equal.
//
// Syntax:
//           bool b = I.isequal(I2);
//           bool b = I.isequal(I2, tol);
//           bool b = I.isequal(p);
//           bool b = I.isequal(p, tol);
//
// Inputs:
//           I2 - interval
//           p - a point, the box [p, p]
//           tol - how far finite bounds may differ (within_tol); default: the repository one
//
// Outputs:
//           b - true if the bounds agree up to tol and the infinite ones are the same
//
// See also: is_intersecting, less_equal

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 1 where the bounds a and b are equal: the same infinities, finite entries up to tol.
Tensor aux_same(const Tensor &a, const Tensor &b, double tol) {
    const Tensor infinite = a.isinf().maximum(b.isinf());
    return Tensor::where(infinite, a.equal(b), within_tol(a, b, tol));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &inf) {
    check_tol(tol_arg, inf.dtype(), "isequal");
}

/// Raises if the inputs of Interval::isequal are wrong.
void aux_check_inputs(const Tensor &p, int elem_rank) {
    if (!(p.ndim() >= elem_rank)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "isequal: the point must be a vector or a matrix, got the shape " +
                      shape_text(p.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Interval::isequal(const Interval &I2, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, inf_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. CORA answers false for a different dimension, it does not raise
    if (inf_.shape() != I2.inf().shape() || elem_rank_ != I2.elem_rank_) {
        return Mask(false, inf_);
    }
    // 3. the present members
    const Tensor mine = priv_present(*this), other = priv_present(I2);
    // 4. two empty members are equal, a member that is empty and one that is not are not
    const Tensor both_empty = (mine.ones_like() - mine).minimum(other.ones_like() - other);
    // 5. the bounds agree
    const Tensor same = priv_all_entries(
        aux_same(inf_, I2.inf(), tol).minimum(aux_same(sup_, I2.sup(), tol)), *this);
    // 6. the mask
    return Mask(Tensor::where(mine.minimum(other), same, both_empty));
}

Mask Interval::isequal(const Tensor &p, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p, elem_rank_);
    }

    // 1. a point as a box
    return isequal(Interval(p, p, elem_rank_, {}), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
