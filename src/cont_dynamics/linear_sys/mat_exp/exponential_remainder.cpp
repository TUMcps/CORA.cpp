// exponential_remainder - the box that encloses the remainder of the exponential's Taylor series
//
//           [-W, W],   W = exp(M) - sum_{i=0}^{max_order} M^i / i!,   M = the entrywise largest |A|
//
// W contains the remainder of every matrix of A. For one matrix without gradient, exp(M) is bounded
// by scaling and squaring in rounding to nearest (priv_squaring_remainder), W being its upper end
// less the lower end of the series; where no halving count below 128 brings M to the norm 1/2, or
// an entry is not finite, W is Inf everywhere. A batch or a gradient takes the matrix exponential,
// with Inf where it is not a number (docs/cora-differences.md).
//
// Syntax:
//           Interval E = mat_exp::exponential_remainder(A, max_order);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           max_order - the order of the series that is summed, nonnegative
//
// Outputs:
//           E - the box [-W, W] (..., n, n)
//
// Errors:
//           Error::dimension_mismatch - A is not square
//           Error::wrong_value - max_order is negative
//
// See also: expm, expm_independent

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/exponentialRemainder.m
// CORALean: ContDynamics/LinearSys/MatExp/Operations/ExponentialRemainder.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "cont_dynamics/linear_sys/private/priv_closed_form_step.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The remainder with e^M bounded by scaling and squaring; a matrix with an entry that is not
/// finite, or no halvings, has the unbounded remainder.
Interval aux_squaring(const Tensor &M, int64_t max_order) {
    const std::vector<double> m = M.data();
    const bool finite = std::all_of(m.begin(), m.end(), [](double x) { return std::isfinite(x); });
    const std::optional<Tensor> W =
        finite ? priv_squaring_remainder(M, 1.0, int(max_order)) : std::nullopt;
    const Tensor delta = W ? *W : M.full_like(M.shape(), std::numeric_limits<double>::infinity());
    return Interval::from_center_delta(M.zeros_like(), delta);
}
/// The remainder by the matrix exponential, for a batch or a gradient: a batch member whose
/// exponential is not a number gets the unbounded remainder.
Interval aux_series(const Tensor &M, int64_t size, int64_t max_order) {
    const Tensor exp_M = M.expm();
    Tensor power = M.eye_like(size), partial = power;
    for (int64_t i = 1; i <= max_order; ++i) {
        power = M.matmul(power);
        partial = partial + power / priv_factorial(i);
    }
    const Tensor width = (exp_M - partial).abs();
    const Tensor not_a_number = exp_M.isnan().max(-1, true).max(-2, true);
    const double infinity = std::numeric_limits<double>::infinity();
    const Tensor unbounded = width.full_like(width.shape(), infinity);
    const Tensor delta = Tensor::where(not_a_number, unbounded, width);
    return Interval::from_center_delta(M.zeros_like(), delta);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of exponential_remainder are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "exponential_remainder: the matrix must be square, got the shape " +
                      shape_text(A.inf().shape()));
    }
    if (!(max_order >= 0)) {
        CORA_FAIL(Error::wrong_value, "exponential_remainder: the order must be nonnegative, got " +
                                          std::to_string(max_order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval mat_exp::exponential_remainder(const Interval &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order);
    }

    // 1. the largest absolute values of the entries
    const Tensor M = A.abs().sup();
    // 2. a single matrix without gradient: scaling and squaring
    if (M.ndim() == 2 && !M.requires_grad()) {
        return aux_squaring(M, max_order);
    }
    // 3. a batch or a gradient takes the matrix exponential (the host matrices are one (n, n))
    return aux_series(M, A.inf().size(-2), max_order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
