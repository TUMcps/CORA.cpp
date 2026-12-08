// derived_expm - the portable matrix exponential: scaling and squaring with a Pade approximant
//
// The default of Tensor::expm; no built-in backend uses it (eigen calls Eigen's exp(), libtorch
// matrix_exp, lean has none), the tests compare them with it. With s the least integer such that
// the 1-norm of A over 2^s is at most 5.3719 (theta_13), the approximant of degree 13 of Higham's
// method, (V - U)^-1 (V + U) of A / 2^s, is squared s times. One s serves the whole batch: that of
// its largest 1-norm. A matrix that is not square raises Error::dimension_mismatch. The result has
// the dtype of A.
//
// Syntax:
//           E = derived::expm(A);
//
// Inputs:
//           A - square matrices (..., n, n)
//
// Outputs:
//           E - the matrix exponentials e^A (..., n, n)
//
// See also: expm, solve, matmul
//
// References:
//    [1] N. J. Higham. "The scaling and squaring method for the matrix exponential revisited", SIAM
//        J. Matrix Anal. Appl. 26(4), 2005, pp. 1179-1193.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Pade 13 coefficients of Higham's scaling and squaring (SIAM J. Matrix Anal. Appl. 2005).
constexpr double kPade[14] = {64764752532480000.0,
                              32382376266240000.0,
                              7771770303897600.0,
                              1187353796428800.0,
                              129060195264000.0,
                              10559470521600.0,
                              670442572800.0,
                              33522128640.0,
                              1323241920.0,
                              40840800.0,
                              960960.0,
                              16380.0,
                              182.0,
                              1.0};
constexpr double kTheta13 = 5.371920351148152;

// Raises if A is no square matrix.
void aux_check_square(const Tensor &A) {
    priv_require_matrix(A, "expm");
    const int64_t n = A.size(-1);
    if (A.size(-2) != n) {
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::expm: needs n x n");
    }
}

// The power s of two by which A is scaled down: the least one with norm / 2^s <= theta13.
int aux_scaling_power(const Tensor &A) {
    const std::vector<double> norms = A.detach().abs().sum(-2).max(-1).data();
    const double norm = norms.empty() ? 0.0 : *std::max_element(norms.begin(), norms.end());
    return norm > kTheta13 ? static_cast<int>(std::ceil(std::log2(norm / kTheta13))) : 0;
}

/// The Pade approximant (V - U)^-1 (V + U) of degree 13 of the exponential of X, with the odd part
/// U and the even part V of its polynomial.
Tensor aux_pade13(const Tensor &X, const Tensor &I) {
    const Tensor X2 = X.matmul(X), X4 = X2.matmul(X2), X6 = X4.matmul(X2);
    const Tensor u_high = X6 * kPade[13] + X4 * kPade[11] + X2 * kPade[9];
    const Tensor U =
        X.matmul(X6.matmul(u_high) + X6 * kPade[7] + X4 * kPade[5] + X2 * kPade[3] + I * kPade[1]);
    const Tensor v_high = X6 * kPade[12] + X4 * kPade[10] + X2 * kPade[8];
    const Tensor V =
        X6.matmul(v_high) + X6 * kPade[6] + X4 * kPade[4] + X2 * kPade[2] + I * kPade[0];
    return (V - U).solve(V + U);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Scaling and squaring with the Pade approximant of degree 13; one scaling for the whole batch.
Tensor derived::expm(const Tensor &A) {
    // 1. a square matrix
    aux_check_square(A);
    // 2. the scaling, so that the norm is below theta
    const int s = aux_scaling_power(A);
    // 3. the scaled matrix and the identity
    const Tensor X = A * std::ldexp(1.0, -s), I = A.eye_like();
    // 4. the Pade approximant of the scaled matrix
    Tensor R = aux_pade13(X, I);
    // 5. undo the scaling by squaring
    for (int k = 0; k < s; ++k) {
        R = R.matmul(R);
    }
    // 6. result
    return R;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
