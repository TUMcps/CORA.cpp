// expm_absolute_bound - CORA's absolute bound of the mapping mimicking exp (expmAbsoluteBound)
//
// A is square, with the spectral radii of |C| t / 2 and (|C| + S) t / 2 below 1 (C the center, S
// the radius), which the checks verify: then the eigenvalue 1 of CORA's block matrix is the n-fold
// one of its last block. G is the block matrix [|C| t / 2, 0, 0; S t / 2, (|C| + S) t / 2, 0; 0, I,
// I]. CORA forms the spectral projector for the eigenvalue 1 from the eigenvectors of G and G';
// here the same limit comes from the block structure by two solves (no eigendecomposition).
// The check B x < x, x = (I - B)^-1 1 > 0 (Collatz-Wielandt) is sound at nearest, u the unit
// roundoff: B_up = fl(B (1 + 16 u)) is above the true (|C| + S) t / 2 (5 roundings of at most
// 5.1 u), and fl(B_up x) (1 + 4 n u) >= B_up x because a sum of n nonnegative products loses at
// most gamma_n; a NaN fails every comparison.
//
// Syntax:
//           Tensor B = mat_exp::expm_absolute_bound(A, t);
//
// Inputs:
//           t >= 0 - the time
//
// Outputs:
//           B - (..., n, n): the last block row of lim G^k times [|C| t; S t; 0]
//
// See also: expm_norm_infinity, abs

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
