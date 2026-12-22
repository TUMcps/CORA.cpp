// priv_krylov_subspace - the order of a Krylov subspace by the bound of its error
//
// The order search of Krylov.subspaceFloat: the order k of the subspace of c grows by `step` until
// the bound of the error of the stored basis (priv_krylov_float.cpp) at tf is at most tol. The
// bound holds for every matrix, not for a nonexpansive one only, and does not overflow for large k.
// Arnoldi is extended pass by pass instead of rerun per order (the same passes), and stops at n
// columns. Also the basis of the first k passes and the products with the system's A.
//
// Syntax:
//           KrylovSearch s = priv_krylov_search(A, c, k0, step, tf, tol, fuel, q, breakdown);
//           auto [V, H] = priv_krylov_basis(s.state, n, k);
//           HostMatVec A = priv_state_matvec(sys);
//
// Inputs:
//           A - the products with the matrix
//           c - the start vector (host)
//           n - the number of states
//           k - the order of the basis
//           k0 - the order of the first try
//           step - how much the order grows per try
//           tf - the time of the bound
//           tol - the tolerance of the bound
//           fuel - the most tries
//           q - the squarings of the exponential
//           breakdown - the happy-breakdown limit
//           sys - the system
//
// Outputs:
//           s - the Arnoldi data, the last order tried, its bound and whether it meets tol
//           V - the basis (n, k), row-major
//           H - the Hessenberg matrix (k, k), row-major
//           A - the products with the system's state matrix
//
// See also: priv_krylov_windows.cpp, priv_krylov_float.cpp
//
// References:
//    [1] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.
//    [2] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       09-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Jawecki.m
// CORALean: ContDynamics/LinearSys/Krylov/Operations/ErrorBoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Extends the iteration to k passes and evaluates the order k: whether its bound meets the
/// tolerance, and the bound.
void aux_try(KrylovSearch &out, const HostMatVec &A, int64_t k, double mu_A, double tf, double tol,
             int q, double breakdown) {
    priv_arnoldi_extend(out.state, A, k, breakdown);
    out.order = k;
    out.ok = priv_krylov_order_ok(out.state, mu_A, k, tf, tol, q);
    out.bound = priv_krylov_error_bound(out.state, mu_A, k, tf, q);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The order search --------------------------------------------------------------------------------

KrylovSearch priv_krylov_search(const HostMatVec &A, const std::vector<double> &c, int64_t k0,
                                int64_t step, double tf, double tol, int64_t fuel, int q,
                                double breakdown) {
    // 1. the iteration starts at v(1) = c / |c|
    KrylovSearch out;
    out.state = priv_arnoldi_start(c);
    // 2. the bound of the quadratic form of A
    const double mu_A = A.quad_bound();
    // 3. the order of the first try, at most n
    int64_t k = std::min(k0, A.n);
    // 4. the order grows until the bound meets the tolerance, A is exhausted or the fuel is spent
    for (int64_t tries = 0;; ++tries) {
        // 4.a the iteration extended to k passes, and the order evaluated
        aux_try(out, A, k, mu_A, tf, tol, q, breakdown);
        // 4.b the search ends
        if (out.ok || A.n <= k || tries >= fuel) {
            break;
        }
        // 4.c one step more
        k = std::min(k + step, A.n);
    }
    // 5. the last order tried
    return out;
}

std::pair<std::vector<double>, std::vector<double>> priv_krylov_basis(const ArnoldiFloat &s,
                                                                      int64_t n, int64_t k) {
    // 1. V (n, k) and H (k, k), zero where the iteration has no entry
    std::vector<double> V(size_t(n * k)), H(size_t(k * k), 0.0);
    // 2. column j: the vector v(j+1) and the entries of the Hessenberg column j
    for (int64_t j = 0; j < k; ++j) {
        for (int64_t r = 0; r < n; ++r) {
            V[size_t(r * k + j)] = s.V[size_t(j)][size_t(r)];
        }
        for (int64_t i = 0; i <= std::min(j + 1, k - 1); ++i) {
            H[size_t(i * k + j)] = s.H[size_t(j)][size_t(i)];
        }
    }
    // 3. the basis and the matrix
    return {std::move(V), std::move(H)};
}

HostMatVec priv_state_matvec(const LinearSys &sys) {
    // 1. the number of states
    const int64_t n = sys.dim();
    // 2. a sparse A is used as it is
    if (const SparseMatrix *S = sys.A_sparse()) {
        return {n, std::make_shared<SparseMatrix>(*S), std::nullopt};
    }
    // 3. a dense A goes through the kernel of a sparse one: the same sets on every compiler
    auto dense = std::make_shared<SparseMatrix>(SparseMatrix::from_dense(sys.A()));
    // 4. the products with the matrix
    return {n, dense, std::nullopt};
}

Tensor priv_krylov_expm(const Tensor &M) {
    // 1. the backend's exponential
    return M.expm();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
