// priv_linear_algebra - simultaneous diagonalization, congruence and generators of shape matrices
//
// Syntax:
//           auto [T, D] = priv_simdiag(M1, M2, tol);
//           Tensor Q = priv_congruence(M, Q);
//           Tensor G = priv_generator_columns(Q);
//
// Inputs:
//           M1 - a symmetric positive definite matrix (n, n)
//           M2 - a symmetric matrix (n, n)
//           tol - the tolerance of the symmetry and of the definiteness
//           M - a matrix (..., m, n)
//           Q - a symmetric matrix (n, n); for the congruence (..., n, n)
//
// Outputs:
//           T - the matrix (n, n) with T M1 T' = I and D = T M2 T' diagonal
//           D - the diagonal matrix T M2 T' (n, n)
//           Q - M Q M' symmetrized (..., m, m)
//           G - the generators (n, n) with G G' = Q, one per column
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
    // 1. both matrices are symmetric up to tol
    const bool symmetric = within_tol(M1, M1.matrix_transpose(), tol).min().item() != 0.0 &&
                           within_tol(M2, M2.matrix_transpose(), tol).min().item() != 0.0;
    // 2. M1 is positive definite and M2 positive semidefinite, else an error
    if (!symmetric || aux_smallest_eigenvalue(M1) < tol || aux_smallest_eigenvalue(M2) < -tol) {
        CORA_FAIL(Error::special_error,
                  "simdiag: both matrices need to be symmetric, the first positive definite and "
                  "the second positive semidefinite");
    }
    // 3. the decomposition M1 = U1 S U1'
    const std::array<Tensor, 3> usv = M1.svd();
    // 4. S^(-1/2)
    const Tensor S_inv_root = (1.0 / usv[1].sqrt()).diag();
    // 5. U1'
    const Tensor U1_t = usv[0].matrix_transpose();
    // 6. the rotation U2 that diagonalizes S^(-1/2) U1' M2 U1 S^(-1/2)
    const Tensor U2 = S_inv_root.matmul(U1_t).matmul(M2).matmul(usv[0]).matmul(S_inv_root).svd()[0];
    // 7. T = U2' S^(-1/2) U1'
    const Tensor T = U2.matrix_transpose().matmul(S_inv_root).matmul(U1_t);
    // 8. T and the diagonal D = T M2 T'
    return {T, T.matmul(M2).matmul(T.matrix_transpose())};
}

Tensor priv_generator_columns(const Tensor &Q) {
    // 1. the decomposition Q = U D U'
    const std::array<Tensor, 3> usv = Q.svd();
    // 2. U diag(sqrt(d)): each column of U scaled by the root of its singular value
    return usv[0].multiply(usv[1].sqrt().matrix_transpose());
}

Tensor priv_congruence(const Tensor &M, const Tensor &Q) {
    // 1. M Q M'
    const Tensor image = M.matmul(Q).matmul(M.matrix_transpose());
    // 2. symmetrized
    return (image + image.matrix_transpose()) * 0.5;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
