// expm_norm_infinity - the closed-form bound of the infinity norm of the exponential's remainder
//
//           v = s1 + s2,   s2 = rS t / (1 - rAS t / 2)
//           s1 = (rA rS t^2 / 2) / (rA rAS t^2 / 4 - (rA + rAS) t / 2 + 1)
//
// rA, rS and rAS are the infinity norms of the center C of A, of its radius S and of |C| + S. The
// first denominator is (1 - rA t / 2) (1 - rAS t / 2) and rA <= rAS, so the formula holds where
// rAS t stays below 2; beyond it (MATLAB CORA gives NaN at 2 and a number that bounds nothing
// above) it raises Error::out_of_domain. Raises Error::wrong_value if t is negative.
//
// Syntax:
//           Tensor v = mat_exp::expm_norm_infinity(A, t);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           t - the time, nonnegative
//
// Outputs:
//           v - the bound, one number per matrix (...)
//
// See also: expm_absolute_bound

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmNormInf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The denominator 1 - rAS t / 2 of the second summand, if it is positive in every member (a NaN is
/// not): the formula divides by it and by (1 - rA t / 2) (1 - rAS t / 2); else
/// Error::out_of_domain.
Tensor aux_positive(const Tensor &one_minus) {
    const Tensor positive = one_minus.zeros_like().less(one_minus);
    if (positive.numel() > 0 && positive.reshape({positive.numel()}).min(0).item() < 1) {
        CORA_FAIL(Error::out_of_domain,
                  "expm_norm_infinity: the formula needs ||A||_inf t < 2 for the interval matrix "
                  "(it is a bound only there)");
    }
    return one_minus;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_norm_infinity are wrong.
void aux_check_inputs(double t) {
    if (!(t >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_norm_infinity: the time must be nonnegative, got " + std::to_string(t));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor mat_exp::expm_norm_infinity(const Interval &A, double t) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(t);
    }

    // 1. the center and the radius
    const Tensor C = A.center(), S = A.half_width();
    // 2. the norm of the center
    const Tensor norm_c = C.matrix_norm(Tensor::Norm::inf);
    // 3. the norm of the radius
    const Tensor norm_s = S.matrix_norm(Tensor::Norm::inf);
    // 4. the norm of their sum
    const Tensor norm_cs = (C.abs() + S).matrix_norm(Tensor::Norm::inf);
    // 5. the order of the scaling
    const double j = 2.0;
    // 6. the numerator of the first summand
    const Tensor numerator = norm_c.multiply(norm_s) * (t * t) / j;
    // 7. its denominator
    const Tensor denominator =
        norm_c.multiply(norm_cs) * (t * t) / (j * j) - (norm_c + norm_cs) * t / j + 1.0;
    // 8. the first summand
    const Tensor summand1 = numerator.divide(denominator);
    // 9. the denominator of the second summand, positive where the formula holds
    const Tensor one_minus =
        aux_positive((norm_cs * t / j).scalar_op(Tensor::Binary::subtract, 1.0, true));
    // 10. the bound, one number per matrix
    return (summand1 + (norm_s * t).divide(one_minus)).squeeze(-1).squeeze(-1);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
