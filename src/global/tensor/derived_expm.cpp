// derived_expm - the expm of derived
//
// Syntax:
//           res = T.derived_expm(A);
//
// Inputs:
//           A - a Tensor
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_require_matrix.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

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

} // namespace


// ===========================================  MAIN  =========================================== //

// Scaling and squaring with the Pade approximant of degree 13; one scaling for the whole batch.
Tensor derived::expm(const Tensor &A) {
    priv_require_matrix(A, "expm");
    const int64_t n = A.size(-1);
    if (A.size(-2) != n) CORA_FAIL(Error::dimension_mismatch, "CoraTensor::expm: needs n x n");
    const std::vector<double> norms = A.detach().abs().sum(-2).max(-1).data();
    const double norm = norms.empty() ? 0.0 : *std::max_element(norms.begin(), norms.end());
    const int s = norm > kTheta13 ? static_cast<int>(std::ceil(std::log2(norm / kTheta13))) : 0;
    const Tensor X = A * std::ldexp(1.0, -s), I = A.eye_like();
    const Tensor X2 = X.matmul(X), X4 = X2.matmul(X2), X6 = X4.matmul(X2);
    const Tensor u_high = X6 * kPade[13] + X4 * kPade[11] + X2 * kPade[9];
    const Tensor U =
        X.matmul(X6.matmul(u_high) + X6 * kPade[7] + X4 * kPade[5] + X2 * kPade[3] + I * kPade[1]);
    const Tensor v_high = X6 * kPade[12] + X4 * kPade[10] + X2 * kPade[8];
    const Tensor V =
        X6.matmul(v_high) + X6 * kPade[6] + X4 * kPade[4] + X2 * kPade[2] + I * kPade[0];
    Tensor R = (V - U).solve(V + U);
    for (int k = 0; k < s; ++k) R = R.matmul(R); // undo the scaling by squaring
    return R;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
