// priv_check_flags - the check of what an own containment method returned
//
// Only what is cheap: the number of the flags, and that what is said to be inside lies in a box
// around the set, up to the tolerance and rounding. A method that says "no" is not checked.
//
// Syntax:
//           priv_check_flags(name, flags, p, lower, upper, tol);
//           priv_check_operand_flags(name, flags, S, box, tol);
//
// Inputs:
//           name - any string: the name of the own method
//           flags - what it returned, one flag per point or one for a set (...)
//           p - the points (..., n)
//           lower - the lower corner of a box around the set (n); undefined if none is at hand
//           upper - the upper corner (n)
//           S - what is asked about: points, a zonotope or an interval
//           box - the box around the set
//           tol - the tolerance of the call
//
// See also: priv_check_flags.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_check_flags.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <string>
#include <variant>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// How far beyond the box a point may lie that is held up to tol.
Tensor aux_slack(const Tensor &bound, double tol) {
    return (bound.abs() + 1.0) * (tol + default_tol(bound.dtype()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_flags(const std::string &name, const Mask &flags, const Tensor &p,
                      const Tensor &lower, const Tensor &upper, double tol) {
    // 1. one flag per point
    Shape batch = p.shape();
    batch.pop_back();
    priv_require_result(flags.tensor().shape() == batch, name,
                        "flags of the shape " + shape_text(flags.tensor().shape()) +
                            " for points of the shape " + shape_text(p.shape()));
    // 2. a point inside the set lies in its box
    if (lower.defined() && p.numel() > 0) {
        const Tensor in = p.greater_equal(lower - aux_slack(lower, tol))
                              .multiply(p.less_equal(upper + aux_slack(upper, tol)))
                              .min(-1);
        priv_require_result((flags.tensor() - in).max().item() <= 0, name,
                            "a point as inside that lies outside the box of the set");
    }
}

void priv_check_flags(const std::string &name, const Mask &flags, const Interval &inner,
                      const Tensor &lower, const Tensor &upper, double tol) {
    // 1. one flag
    priv_require_result(flags.tensor().ndim() == 0, name, "more than one flag for one set");
    // 2. a set inside has its box in the box of the set; the empty set is in every set
    if (lower.defined() && flags.all() && !inner.is_empty()) {
        const bool in =
            inner.inf().greater_equal(lower - aux_slack(lower, tol)).min().item() != 0 &&
            inner.sup().less_equal(upper + aux_slack(upper, tol)).min().item() != 0;
        priv_require_result(in, name, "true for a set that leaves the box of the set");
    }
}

void priv_check_operand_flags(
    const std::string &name, const Mask &flags,
    const std::variant<const Tensor *, const Zonotope *, const Interval *> &S, const Interval &box,
    double tol) {
    // 1. points
    if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        priv_check_flags(name, flags, **p, box.inf(), box.sup(), tol);
        return;
    }
    // 2. a set by its box
    const Zonotope *const *Z = std::get_if<const Zonotope *>(&S);
    const Interval inner = Z != nullptr ? (*Z)->interval() : *std::get<const Interval *>(S);
    // 3. it lies in the box of the set
    priv_check_flags(name, flags, inner, box.inf(), box.sup(), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
