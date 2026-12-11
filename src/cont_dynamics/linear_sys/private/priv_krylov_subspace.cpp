// priv_krylov_subspace - the order of a Krylov subspace by the bound of its error
//
// The order k of the subspace of v grows by krylov_step until the bound of the error of the stored
// basis (priv_krylov_float.cpp) at the final time is at most krylov_error. The bound holds for
// every matrix, not for a nonexpansive one only, and does not overflow for large k. Arnoldi is
// extended pass by pass instead of rerun per order (the same passes), and stops at n columns.
//
// Syntax:
//           KrylovSubspace S = priv_krylov_subspace(A, v, order, error, step, t_final, like);
//
// Inputs:
//           A - the products with the matrix
//           v - the start vector (host)
//           order - the order of the first try (in), the order found (out)
//           krylov_error - the tolerance of the bound
//           step - how much the order grows per try
//           t_final - the time of the bound
//           like - a tensor (...) with the backend, device and dtype of the result
//
// Outputs:
//           S - the subspace of the order found: its basis (n, k), the Hessenberg matrix
//               (k, k), the scale |v|, the error bound and whether it meets the tolerance
//
// See also: priv_reach_krylov, priv_krylov_float
//
// References:
//    [1] T. Jawecki, W. Auzinger, O. Koch. "Computable upper error bounds for Krylov
//        approximations to matrix exponentials and associated phi-functions", BIT Numerical
//        Mathematics, 2020.
//    [2] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       09-November-2026
// Last update:   12-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Jawecki.m
// CORALean: ContDynamics/LinearSys/Krylov/Operations/ErrorBoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_krylov.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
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

KrylovSubspace priv_krylov_subspace(const HostMatVec &A, const std::vector<double> &v,
                                    int64_t &order, double krylov_error, int krylov_step,
                                    double t_final, const Tensor &like) {
    // 1. the order of the first try, then krylov_step more until the bound meets the tolerance
    const KrylovSearch found =
        priv_krylov_search(A, v, std::max<int64_t>(order, 1), krylov_step, t_final, krylov_error,
                           A.n, kKrylovSquarings, machine_eps());
    // 2. the iteration, the order found and the number of states
    const ArnoldiFloat &s = found.state;
    const int64_t k = found.order, n = A.n;
    // 3. the order found is returned
    order = k;
    // 4. V (n, k) and H (k, k) from the first k vectors and columns
    const auto [V, H] = priv_krylov_basis(s, n, k);
    // 5. the tensors like `like`, with the scale, the order and the bound
    return {Tensor::like(like, V, {n, k}),
            Tensor::like(like, H, {k, k}),
            s.nu,
            k,
            found.ok,
            found.bound};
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

void priv_krylov_require_ok(const KrylovSubspace &S, double krylov_error, const char *caller) {
    // 1. a subspace within the tolerance is fine
    if (S.ok) {
        return;
    }
    // 2. any other is refused, with its order and bound
    CORA_FAIL(Error::not_converged,
              std::string(caller) + ": the Krylov subspace of order " + std::to_string(S.order) +
                  " has the error bound " + std::to_string(S.bound) + ", above krylov_error " +
                  std::to_string(krylov_error) + " (e^{t mu} of its growth rate mu is large)");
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

HostMatVec priv_integrator_matvec(const HostMatVec &A, const std::vector<double> &u) {
    // 1. the products with [A u; 0 0]: A with the column u appended, and a zero row
    return {A.n + 1, std::make_shared<SparseMatrix>(A.M->augment_column(u)), std::nullopt};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
