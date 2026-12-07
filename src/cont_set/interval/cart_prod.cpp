// cart_prod - the Cartesian product with a box or a point, as CORA's interval.cartProd_
//
// An empty operand returns the other; nothing rounds.
//
// Syntax:
//           Interval P = I.cart_prod(I2);
//           Interval P = I.cart_prod(p);
//           Interval P = Interval::cart_prod(p, I);
//
// Inputs:
//           I2 - interval
//           p - a point (..., m)
//
// Outputs:
//           P - the coordinates joined (I first), or for rows the rows joined side by side
//
// See also: cat, cart_prod (registry)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_join.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dimension the boxes join along: 1 for two boxes, 2 for two interval matrices of one row,
/// else 0.
int aux_join_dim(const Interval &I, const Interval &I2) {
    if (I.elem_rank() == 1 && I2.elem_rank() == 1 && priv_joinable(I, I2, 1)) {
        return 1;
    }
    const bool rows = I.elem_rank() == 2 && I2.elem_rank() == 2 && I.dim() == 1 && I2.dim() == 1;
    return rows && priv_joinable(I, I2, 2) ? 2 : 0;
}

/// What the check of a point says.
std::string aux_point_message(const Tensor &p) {
    return "cart_prod: the point must be a vector (..., m), got " + shape_text(p.shape());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::cart_prod are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2) {
    // an empty operand is neutral
    if (self.is_empty() || I2.is_empty()) {
        return;
    }
    if (!(aux_join_dim(self, I2) != 0)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "cart_prod: the intervals must both be boxes or both rows of one batch shape, "
                  "got the bounds " +
                      shape_text(self.inf().shape()) + " and " + shape_text(I2.inf().shape()));
    }
}

/// Raises if the inputs of Interval::cart_prod are wrong.
void aux_check_inputs(const Tensor &p) {
    if (!(p.ndim() >= 1)) {
        CORA_FAIL(Error::dimension_mismatch, aux_point_message(p));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::cart_prod(const Interval &I2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2);
    }

    // 1. an empty operand is neutral
    if (is_empty()) {
        return I2;
    }
    // 2. nothing to join
    if (I2.is_empty()) {
        return *this;
    }
    // 3. the joined box, along the join dimension
    return priv_join({*this, I2}, aux_join_dim(*this, I2));
}

Interval Interval::cart_prod(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p);
    }

    // 1. the point is the degenerate box [p, p]
    return cart_prod(Interval(p, p));
}

Interval Interval::cart_prod(const Tensor &p, const Interval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p);
    }

    // 1. the point is the degenerate box [p, p]
    return Interval(p, p).cart_prod(I);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
