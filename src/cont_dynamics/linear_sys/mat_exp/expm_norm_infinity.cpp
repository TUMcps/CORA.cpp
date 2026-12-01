// expm_norm_infinity - CORA's bound of the norm of the mapping mimicking exp, expmNormInf
//
// s1 = (rA rS t^2 / 2) / (rA rAS t^2 / 4 - (rA + rAS) t / 2 + 1), with the infinity norms rA of
// the center, rS of the radius and rAS of |center| + radius. It is CORA's formula, which is not
// checked for a vanishing denominator.
//
// Syntax:
//           Tensor v = mat_exp::expm_norm_infinity(A, t);
//
// Inputs:
//           t >= 0 - the time
//
// Outputs:
//           v - (...): s2 + s1 with s2 = rS t / (1 - rAS t / 2)
//
// See also: expm_absolute_bound, infinity_norm

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmNormInf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_norm_infinity are wrong.
void aux_check_inputs(double t) {
    if (!(t >= 0))
        CORA_FAIL(Error::wrong_value,
                  "expm_norm_infinity: the time must be nonnegative, got " + std::to_string(t));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor mat_exp::expm_norm_infinity(const Interval &A, double t) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(t);

    const Tensor C = A.center(), S = A.half_width();
    const Tensor norm_c = C.matrix_norm(Tensor::Norm::inf);
    const Tensor norm_s = S.matrix_norm(Tensor::Norm::inf);
    const Tensor norm_cs = (C.abs() + S).matrix_norm(Tensor::Norm::inf);
    const double j = 2.0;
    // the quotient of the two terms, with CORA's order of operations
    const Tensor numerator = norm_c.multiply(norm_s) * (t * t) / j;
    const Tensor denominator =
        norm_c.multiply(norm_cs) * (t * t) / (j * j) - (norm_c + norm_cs) * t / j + 1.0;
    const Tensor summand1 = numerator.divide(denominator);
    const Tensor one_minus = (norm_cs * t / j).scalar_op(Tensor::Binary::subtract, 1.0, true);
    // the matrix norms are (..., 1, 1); the bound is one number per matrix (...)
    return (summand1 + (norm_s * t).divide(one_minus)).squeeze(-1).squeeze(-1);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
