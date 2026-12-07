// norm - the norm of the largest member of a box, as CORA's interval.norm_
//
// For type two (default) the 2-norm of max(|inf|, |sup|) of a column; a matrix is refused, as by
// CORA's intervalMatrix (CORA's interval takes the spectral norm). Else that norm of
// |center| + rad. A box answers every method of CORA alike ("exact", "ub", "ub_convex"), so method
// is only checked.
//
// Syntax:
//           Tensor v = I.norm();
//           Tensor v = I.norm(type);
//           Tensor v = I.norm(type, method);
//           Tensor v = I.norm(type) with type one, two, inf or fro;
//
// Inputs:
//           type - a norm
//           method - a string
//
// Outputs:
//           v - (...); -Inf for an empty interval
//
// See also: rad, center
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

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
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
        // the matrix norm of the bounds as matrices (a box is a column)
        const Tensor largest = center().abs() + half_width();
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
