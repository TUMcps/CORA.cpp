// priv_linear_algebra - simultaneous diagonalization, congruence and generators of shape matrices
//
// Syntax:
//           auto [T, D] = priv_simdiag(M1, M2, tol);
//           Tensor Q = priv_congruence(M, Q);
//           Tensor G = priv_generator_columns(Q);
//
// Inputs:
//           M1, M2, Q - symmetric matrices (n, n) (the congruence: (..., n, n));  M - (..., m, n)
//
// Outputs:
//           T - with T M1 T' = I and D = T M2 T' diagonal; M Q M' symmetrized; G with G G' = Q
//
// See also: priv.h, Ellipsoid::is_bigger, Ellipsoid::is_bad_dir

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: global/functions/helper/sets/contSet/ellipsoid/simdiag.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"

#include <array>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The smallest eigenvalue of the symmetric matrix M.
double aux_smallest_eigenvalue(const Tensor &M) { return M.eigh().first.min().item(); }

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_simdiag(const Tensor &M1, const Tensor &M2, double tol) {
    const bool symmetric = within_tol(M1, M1.matrix_transpose(), tol).min().item() != 0.0 &&
                           within_tol(M2, M2.matrix_transpose(), tol).min().item() != 0.0;
    if (!symmetric || aux_smallest_eigenvalue(M1) < tol || aux_smallest_eigenvalue(M2) < -tol) {
        CORA_FAIL(Error::special_error,
                  "simdiag: both matrices need to be symmetric, the first positive definite and "
                  "the second positive semidefinite");
    }
    const std::array<Tensor, 3> usv = M1.svd();
    const Tensor S_inv_root = (1.0 / usv[1].sqrt()).diag();
    const Tensor U1_t = usv[0].matrix_transpose();
    const Tensor U2 = S_inv_root.matmul(U1_t).matmul(M2).matmul(usv[0]).matmul(S_inv_root).svd()[0];
    const Tensor T = U2.matrix_transpose().matmul(S_inv_root).matmul(U1_t);
    return {T, T.matmul(M2).matmul(T.matrix_transpose())};
}

Tensor priv_generator_columns(const Tensor &Q) {
    const std::array<Tensor, 3> usv = Q.svd();
    // U diag(sqrt(d)): each column of U scaled by the root of its singular value
    return usv[0].multiply(usv[1].sqrt().matrix_transpose());
}

Tensor priv_congruence(const Tensor &M, const Tensor &Q) {
    const Tensor image = M.matmul(Q).matmul(M.matrix_transpose());
    return (image + image.matrix_transpose()) * 0.5;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
