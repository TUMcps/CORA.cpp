// reduce_over_domain - one halfspace for all rows over an interval
//
// The rows are normalized to unit length. The interval A holds the least and the largest entry of
// every column, the interval b the least and the largest offset. The halfspace has the center of A
// as its normal and the offset b - (A - center)' dom: its supremum for "outer" (a halfspace that
// contains the set over dom) or its infimum for "inner" (one that the set contains over dom).
//
// Syntax:
//           Pres = P.reduce_over_domain(dom);
//           Pres = P.reduce_over_domain(dom, type);
//
// Inputs:
//           P - polytope of dimension n in halfspace form
//           dom - an interval of dimension n
//           type - which halfspace is returned (optional):
//             "outer" (default)   a halfspace that contains the set over dom
//             "inner"             a halfspace that the set contains over dom
//
// Outputs:
//           Pres - a polytope of one row
//
// See also: Polytope::normalize_constraints, Polytope::reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/reduceOverDomain.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::reduce_over_domain are wrong.
void aux_check_inputs(const Polytope &self, const std::string &type, const Tensor &A,
                      const Interval &dom) {
    if (!(type == "outer" || type == "inner")) {
        CORA_FAIL(Error::wrong_value, "the type must be outer or inner, got '" + type + "'");
    }
    if (!(self.is_h_rep() && A.ndim() == 2 && A.shape()[0] > 0)) {
        CORA_FAIL(Error::special_error, std::string("it needs a single polytope with halfspaces"));
    }
    if (!(dom.dim() == self.dim() && dom.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the domain must be an interval of dimension " +
                                                 std::to_string(self.dim()) + ", got the shape " +
                                                 shape_text(dom.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::reduce_over_domain(const Interval &dom, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, type, A_, dom);
    }

    // 1. the factor of every row to unit length (1 for a zero row)
    const Tensor length = A_.vector_norm(Tensor::Norm::two, -1, true);
    const Tensor factor = length.ones_like().divide(
        Tensor::where(length.greater(length.zeros_like()), length, length.ones_like()));
    // 2. the ranges of the entries of the unit rows
    const Tensor rows = A_.multiply(factor);
    const Interval A(rows.min(0), rows.max(0));
    // 3. ranges of the offsets
    const Tensor offsets = b_.multiply(factor.squeeze(-1));
    const Interval b(offsets.min(0, true), offsets.max(0, true));
    // 4. the reduced row
    const Tensor reduced = A.center();
    // 5. b - (A - reduced)' dom, an interval of one number
    const Interval offset = b.minus((A.minus(reduced)).times(dom).sum(1));
    // 6. the halfspace
    return {reduced.expand_dims(0), type == "outer" ? offset.sup() : offset.inf()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
