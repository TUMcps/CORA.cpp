// expm_absolute_bound - the bound of the absolute value of the exponential of an interval matrix
//
//           B >= |exp(M t)|   entrywise, for every M in [A]
//
// With the center C and the radius S of A, B1 = |C| t / 2, B2 = (|C| + S) t / 2 and C21 = S t / 2:
//
//           B = (I - B2)^-1 (C21 (I - B1)^-1 |C| t + S t)
//
// which is the last block row of the limit of G^k [|C| t; S t; 0] for the block matrix G = [B1, 0,
// 0; C21, B2, 0; 0, I, I]. The bound needs the spectral radius of B2 below 1, which the function
// certifies before it solves: B x < x for x = (I - B2')^-1 1 > 0 (Collatz-Wielandt), with B2' =
// fl(B2 (1 + 16 u)) above the true B2 for the unit roundoff u, so the check holds in rounding to
// nearest.
//
// Syntax:
//           Tensor B = mat_exp::expm_absolute_bound(A, t);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           t - the time, nonnegative
//
// Outputs:
//           B - the bound (..., n, n)
//
// Errors:
//           Error::dimension_mismatch - A is not square
//           Error::wrong_value - t is negative, or the spectral radius of (|C| + S) t / 2 is not
//             below 1
//
// See also: expm_norm_infinity

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmAbsoluteBound.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <cstdint>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// True if the spectral radius of the nonnegative B (n x n, every member of a batch) is below 1.
// Collatz-Wielandt check B x < x for B enlarged by 16 u (see the docstring).
bool aux_spectral_radius_below_one(const Tensor &B, const Tensor &I) {
    const double u = machine_eps() / 2;
    const int64_t n = B.shape()[B.ndim() - 1];
    const Tensor B_up = B * (1.0 + 16 * u);
    const Tensor x = (I - B_up).solve(B.ones_like().max(-1, true));
    const Tensor y = B_up.matmul(x) * (1.0 + 4 * double(n) * u);
    return x.min().item() > 0 && y.less(x).min().item() > 0;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_absolute_bound are wrong.
void aux_check_inputs(const Interval &A, double t) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_absolute_bound: the matrix must be square, got the shape " +
                      shape_text(A.inf().shape()));
    }
    if (!(t >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_absolute_bound: the time must be nonnegative, got " + std::to_string(t));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor mat_exp::expm_absolute_bound(const Interval &A, double t) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, t);
    }

    // 1. the center, the radius and the identity
    const Tensor C = A.center(), S = A.half_width(), I = C.eye_like(A.inf().size(-2));
    // 2. the absolute values of the center
    const Tensor abs_C = C.abs();
    // 3. the order of the scaling
    const double j = 2.0;
    // 4. the matrices of the three series
    const Tensor B1 = abs_C * t / j, B2 = (abs_C + S) * t / j, C21 = S * t / j;

    // 5. the spectral radius of (|C| + S) t / 2 is below 1
    if (!(aux_spectral_radius_below_one(B2, I))) {
        CORA_FAIL(Error::wrong_value,
                  "expm_absolute_bound: the spectral radius of (|C| + S) t / 2 must be below 1");
    }
    // 6. the sum of the first sequence
    const Tensor Y = (I - B1).solve(abs_C * t);
    // 7. the bound on the matrix exponential
    return (I - B2).solve(C21.matmul(Y) + S * t);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
