// priv_krylov_inputs - the constant input and the input solution of reach with alg::Krylov
//
// Both run Arnoldi on the integrator system [A u; 0 0] from e_{n+1}, whose state rows of
// e^{[A u; 0 0] t} e_{n+1} are the solution of x' = A x + u from 0. The constant input keeps the
// subspace for every step and the curvature C V G(H) H e^{H t} e_1 of the step that starts at t (G
// the input correction matrix; CORA has C V G(H) e_1 in every step, docs/cora-differences.md). The
// input solution sums, per generator u of V, the Taylor terms V H^i e_1 dt^i / i! (i = 1..eta+1) as
// generators and the supremum of V E(H) e_1 (E the remainder) as a box: entries below eps of the
// box are 0, and krylov_error times the number of generators is added to it when
// krylov_error > 2 eps.
//
// Syntax:
//           KrylovConstantInput u = priv_krylov_constant_input(A, u_trans, C, alg, t_final);
//           Zonotope RV = priv_krylov_input_solution(A, V, alg, t_final);
//
// Inputs:
//           A - the products with the state matrix
//           u_trans - the constant input B u (host, n)
//           C - the output matrix (p, n)
//           V - the centered input set B U of the state space
//           alg - the options
//           t_final - the time of the error bound
//
// Outputs:
//           u - the subspace, mapped by C, and the input curvature
//           RV - the input solution of the first step (n)
//
// See also: priv_reach_krylov, priv_krylov_subspace
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_krylov_R_uTrans.m
// CORA: contDynamics/@linearSys/private/priv_inputSolution_Krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Helpers -----------------------------------------------------------------------------------------

/// The first column of an interval matrix.
Interval aux_first_column(const Interval &M) {
    return {M.inf().slice(-1, 0, 1).squeeze(-1), M.sup().slice(-1, 0, 1).squeeze(-1)};
}

/// e_{n+1}, the equivalent initial state of the integrator system.
std::vector<double> aux_last_unit(int64_t n) {
    std::vector<double> e(size_t(n) + 1, 0.0);
    e[size_t(n)] = 1.0;
    return e;
}

/// What the generators of V add to the input solution: the Taylor terms, the remainders' sum and
/// the sum of the bounds of the errors of the subspaces.
struct InputTerms {
    std::vector<Tensor> terms;
    Tensor error;
    double bound;
};

/// Generator g of V (n entries), none if it is zero.
std::optional<std::vector<double>> aux_nonzero_generator(const std::vector<double> &G, int64_t g,
                                                         int64_t n) {
    std::vector<double> u(static_cast<size_t>(n));
    bool zero = true;
    for (int64_t r = 0; r < n; ++r) {
        u[size_t(r)] = G[size_t(g * n + r)];
        zero = zero && within_tol(u[size_t(r)], 0.0);
    }
    return zero ? std::nullopt : std::optional(std::move(u));
}

/// Adds the generator u: its subspace of [A u; 0 0], the Taylor terms V H^i e_1 dt^i / i! (i =
/// 1..eta+1) of the state rows, and the supremum of the remainder over the state rows.
void aux_add_generator(InputTerms &sum, const HostMatVec &A, const std::vector<double> &u,
                       const alg::Krylov &alg, double t_final, const Tensor &like, int64_t &order) {
    const int64_t n = A.n;
    const double dt = alg.time_step;
    const HostMatVec integrator = priv_integrator_matvec(A, u);
    const KrylovSubspace S = priv_krylov_subspace(integrator, aux_last_unit(n), order,
                                                  alg.krylov_error, alg.krylov_step, t_final, like);
    priv_krylov_require_ok(S, alg.krylov_error);
    sum.bound += S.bound;
    // the Taylor terms V H^i e_1 dt^i / i!, i = 1..eta+1, of the state rows
    Tensor power = S.H;
    for (int i = 1; i <= alg.taylor_terms + 1; ++i) {
        if (i > 1) {
            power = power.matmul(S.H);
        }
        const Tensor term = S.V.matmul(power.slice(-1, 0, 1)) * std::pow(dt, i) / priv_factorial(i);
        sum.terms.push_back(term.slice(0, 0, n));
    }
    // the remainder of the series, its supremum over the state rows
    const Interval E = LinearSys(S.H).expm_remainder(dt, alg.taylor_terms);
    sum.error =
        sum.error + aux_first_column(E).linear_map(S.V).supremum().slice(0, 0, n).expand_dims(-1);
}

/// The sum over the nonzero generators of V, each in the subspace of [A u; 0 0].
InputTerms aux_sum_generators(const HostMatVec &A, const Zonotope &V, const alg::Krylov &alg,
                              double t_final) {
    const Tensor &like = V.center(); // the backend and the dtype
    const int64_t n = A.n, m = V.nr_generators();
    const std::vector<double> G = V.generators().data(); // one generator per row
    InputTerms sum{{}, like.zeros_like({n, 1}), 0.0};
    int64_t order = 1;
    for (int64_t g = 0; g < m; ++g) {
        const std::optional<std::vector<double>> u = aux_nonzero_generator(G, g, n);
        if (u) {
            aux_add_generator(sum, A, *u, alg, t_final, like, order);
        }
    }
    return sum;
}

/// The box of the remainders (entries below eps are 0), widened by the ball of the subspace errors:
/// a ball of 2-norm `bound` in the box of its radius.
Interval aux_remainder_box(const Tensor &error, double bound, const Tensor &like, int64_t n) {
    std::vector<double> radius = error.data();
    for (double &r : radius) {
        if (std::abs(r) < machine_eps()) {
            r = 0.0;
        }
    }
    const Tensor r = Tensor::like(like, radius, {n});
    Interval box(r.negative(), r);
    if (bound > 0) {
        const Tensor red = like.full_like({n}, bound);
        box = box + Interval(red.negative(), red);
    }
    return box;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The constant input ------------------------------------------------------------------------------

KrylovConstantInput priv_krylov_constant_input(const HostMatVec &A, const std::vector<double> &u,
                                               const Tensor &C, const alg::Krylov &alg,
                                               double t_final) {
    // 1. the number of states and the order of the subspace, which the iteration extends
    const int64_t n = A.n;
    int64_t order = 1;
    // 2. the subspace of [A u; 0 0] from e_{n+1}
    const KrylovSubspace S =
        priv_krylov_subspace(priv_integrator_matvec(A, u), aux_last_unit(n), order,
                             alg.krylov_error, alg.krylov_step, t_final, C);
    // 3. the error of the subspace is within the tolerance
    priv_krylov_require_ok(S, alg.krylov_error);
    // 4. the state rows of the basis
    const Tensor V_state = S.V.slice(0, 0, n);
    // 5. the correction matrix of the constant input, |e_{n+1}| = 1
    const Interval G = LinearSys(S.H).correction_matrix_input(alg.time_step, alg.taylor_terms);
    // 6. the subspace mapped by C, the input matrix, the correction matrix and the error bound
    const bool active = S.H.slice(-1, 0, 1).abs().max().item() > 0;
    return {C.matmul(V_state), S.H, V_state, G, S.bound, active};
}

Zonotope priv_krylov_input_curvature(const KrylovConstantInput &u, const Tensor &C,
                                     double t_start) {
    // 1. no input, no curvature
    if (!u.active) {
        return {C.zeros_like({C.shape()[0]}), C.zeros_like({0, C.shape()[0]})};
    }
    // 2. V H^i e_1 = A^(i-1) u: G(H) is applied to H e^{H t_start} e_1, as the flow of a step is
    const Tensor w = u.H.matmul(priv_krylov_expm(u.H * t_start).slice(-1, 0, 1));
    const Interval Gw = u.G.matmul(w);
    // 3. the curvature as a zonotope of the outputs
    const Interval Gv(Gw.inf().squeeze(-1), Gw.sup().squeeze(-1));
    return Gv.linear_map(u.V_state).zonotope().linear_map(C);
}


// The input solution ------------------------------------------------------------------------------

Zonotope priv_krylov_input_solution(const HostMatVec &A, const Zonotope &V, const alg::Krylov &alg,
                                    double t_final) {
    // 1. the number of states and the backend and dtype of the result
    const int64_t n = A.n;
    const Tensor &like = V.center();
    // 2. the terms, the remainders and the bounds of the generators of V, each in its subspace
    const InputTerms sum = aux_sum_generators(A, V, alg, t_final);
    // 3. the box of the remainders, widened by the subspace errors
    const Interval box = aux_remainder_box(sum.error, sum.bound, like, n);
    // 4. the terms are columns; as generator rows
    const Tensor generators = sum.terms.empty() ? like.zeros_like({0, n})
                                                : Tensor::concat(sum.terms, -1).matrix_transpose();
    // 5. the Taylor terms as generators, plus the box
    return Zonotope(like.zeros_like({n}), generators) + box.zonotope();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
