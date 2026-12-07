// is_intersecting - whether two boxes meet, as CORA's interval.isIntersecting_
//
// False if one is empty; for a point, whether it is in the box (up to tol); for a batch, true if
// all members do. Every entry of an interval matrix counts (CORA tests only the first max(rows,
// columns)).
//
// Syntax:
//           bool b = I.is_intersecting(I2);
//           bool b = I.is_intersecting(I2, tol);
//           bool b = I.is_intersecting(I2, method);
//           bool b = I.is_intersecting(I2, method, tol);
//           bool b = I.is_intersecting(p);
//           bool b = I.is_intersecting(p, tol);
//           bool b = I.is_intersecting(p, method);
//           bool b = I.is_intersecting(p, method, tol);
//
// Inputs:
//           I2 - interval of the dimension of I
//           p - a point (..., n)
//           tol - how far apart the bounds may be (as within_tol); default: the repository one
//           method - a string
//
// Outputs:
//           b - true if in every coordinate the bounds overlap up to tol
//
// See also: contains, intersect

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@interval/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 1 where a <= b, or a and b agree up to tol.
Tensor aux_below(const Tensor &a, const Tensor &b, double tol) {
    return a.less_equal(b).maximum(within_tol(a, b, tol));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::is_intersecting are wrong.
void aux_check_inputs(const Interval &self, const Tol &tol_arg, const Tensor &inf,
                      const Interval &I2) {
    check_tol(tol_arg, inf.dtype(), "is_intersecting");
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "is_intersecting: the intervals differ in dimension, " +
                      std::to_string(self.dim()) + " and " + std::to_string(I2.dim()));
    }
}

/// Raises if the inputs of Interval::is_intersecting are wrong.
void aux_check_inputs(const Interval &self, const Tol &tol_arg, const Tensor &inf, int elem_rank,
                      const Tensor &p) {
    check_tol(tol_arg, inf.dtype(), "is_intersecting");
    if (!(elem_rank == 1 && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "is_intersecting: the point must be a vector of the dimension " +
                      std::to_string(self.dim()) + " of the interval, got the shape " +
                      shape_text(p.shape()));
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

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. the lower bound of the box that starts first lies below the upper bound of the other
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

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. a point meets if contained
    return contains(p, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
