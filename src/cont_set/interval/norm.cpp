// norm - the largest norm of the members of an interval
//
// For type two (the default) the 2-norm of max(|inf|, |sup|), for an interval or a column of
// bounds. An interval matrix with more than one column and type two is refused with
// Error::wrong_value. For another norm type the matrix norm of |center| + half_width, with an
// interval taken as the column (n, 1). Every method gives the same answer, so the method is only
// checked. An empty interval has the norm -Inf.
//
// Syntax:
//           v = I.norm();
//           v = I.norm(type);
//           v = I.norm(type, method);
//
// Inputs:
//           I - an interval with bounds (batch..., n) or an interval matrix (batch..., r, c)
//           type - which norm (optional):
//             Tensor::Norm::one             the largest absolute column sum
//             Tensor::Norm::two (default)   the 2-norm
//             Tensor::Norm::inf             the largest absolute row sum
//             Tensor::Norm::fro             the Frobenius norm
//           method - how the norm is computed (optional); any other string is Error::wrong_value:
//             "ub" (default)   the norm of the largest member
//             "exact"          the same as "ub": the interval has one algorithm
//             "ub_convex"      the same as "ub"
//
// Outputs:
//           v - the norm of the largest member (batch...)
//
// See also: half_width, center
//
// References:
//    [1] R. Farhadsefat, J. Rohn, T. Lotfi. "Norms of interval matrices", Institute of Computer
//        Science, Czech Academy of Sciences.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@interval/norm_.m
// CORA: matrixSet/@intervalMatrix/norm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest absolute entry of the interval: |c| + r, or the larger absolute bound where a bound
/// is infinite (an infinite bound has no center).
Tensor aux_largest_entries(const Interval &I) {
    const Tensor r = I.half_width();
    return Tensor::where(r.isfinite(), I.center().abs() + r, I.inf().abs().maximum(I.sup().abs()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::norm are wrong.
void aux_check_inputs(const std::string &method, int elem_rank, const Tensor &inf,
                      Tensor::Norm type) {
    if (!(method == "exact" || method == "ub" || method == "ub_convex")) {
        CORA_FAIL(Error::wrong_value,
                  "norm: the method must be 'exact', 'ub' or 'ub_convex', got '" + method + "'");
    }
    const bool column = elem_rank == 1 || inf.size(-1) == 1;
    if (!(type != Tensor::Norm::two || column)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("norm: the 2-norm of an interval matrix is not supported, "
                              "use 1, Inf or 'fro'"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::norm(Tensor::Norm type, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, elem_rank_, inf_, type);
    }

    // 1. empty
    if (is_empty()) {
        return inf_.full_like(batch_shape(), -std::numeric_limits<double>::infinity());
    }
    // 2. other norms
    if (type != Tensor::Norm::two) {
        // the matrix norm of the bounds as matrices (an interval is a column)
        const Tensor largest = aux_largest_entries(*this);
        const Tensor M = elem_rank_ == 1 ? largest.expand_dims(-1) : largest;
        return M.matrix_norm(type).squeeze(-1).squeeze(-1);
    }
    // 3. a column is a vector: its 2-norm
    const Tensor largest = inf_.abs().maximum(sup_.abs());
    // 4. a vector
    if (elem_rank_ == 1) {
        return largest.vector_norm(Tensor::Norm::two, -1);
    }
    // 5. a matrix
    return largest.vector_norm(Tensor::Norm::two, -2).squeeze(-1);
}

Tensor Interval::norm_impl(Tensor::Norm type, const std::string &method) const {
    // 1. the norm
    return norm(type, method);
}


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
