// exponential_remainder - the remainder of the Taylor series of the matrix exponential, as CORA's
//
// It contains the remainder of every matrix of A. e^|A| is CORALean's enclosure by scaling and
// squaring (MatExp.exponentialRemainder, LinearSys.expRemainderSquaringFloat at the step 1), the
// remainder its upper end less the series' lower end, bit for bit at nearest; where no count below
// 128 halves |A| to norm 1/2, Inf everywhere. CORA calls expm, which no float guarantees; a batch
// or a gradient still does (Inf where exp(|A|) is not a number).
//
// Syntax:
//           Interval E = mat_exp::exponential_remainder(A, max_order);
//
// Inputs:
//           max_order - the order of the series that is summed;  A is square
//
// Outputs:
//           E - [-W, W] with W = exp(|A|) - sum_{i <= max_order} |A|^i / i!
//
// See also: expm, abs

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/exponentialRemainder.m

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
/// The remainder by CORALean's float definition, e^M by scaling and squaring; a matrix with an
/// entry that is not finite, or no halvings, has CORA's unbounded remainder.
Interval aux_squaring(const Tensor &M, int64_t max_order) {
    const std::vector<double> m = M.data();
    const bool finite = std::all_of(m.begin(), m.end(), [](double x) { return std::isfinite(x); });
    const std::optional<Tensor> W =
        finite ? priv_squaring_remainder(M, 1.0, int(max_order)) : std::nullopt;
    const Tensor delta = W ? *W : M.full_like(M.shape(), std::numeric_limits<double>::infinity());
    return Interval::from_center_delta(M.zeros_like(), delta);
}
/// The remainder by CORA's expm, for a batch or a gradient: a batch member whose exponential is
/// not a number gets the unbounded remainder.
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
    // 2. a single matrix without gradient: CORALean's float definition
    if (M.ndim() == 2 && !M.requires_grad()) {
        return aux_squaring(M, max_order);
    }
    // 3. a batch or a gradient keeps CORA's expm (the host matrices are one (n, n))
    return aux_series(M, A.inf().size(-2), max_order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
