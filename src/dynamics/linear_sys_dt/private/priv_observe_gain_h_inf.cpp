// priv_observe_gain_h_inf - the gains of Nom-G and Hinf-G, and the certificate of ESO-C and ESO-D
//
// For the error e+ = (A - L C) e + E b - L F c of a Luenberger observer, V(e) = e'P e and a
// matrix Q the inequality [1]
//
//           V(e+) - V(e) <= -e'Q e + g (|b|^2 + |c|^2)
//
// is a matrix inequality in P, Y = P L and g. Hinf-G has the least g for Q = I: the least gain g of
// the energy from the disturbances to the error. With Q >= l P the set V(e) <= g / l (|b|^2 +
// |c|^2) holds the errors, which ESO-C and ESO-D use [2, 3]. Nom-G leaves out the disturbances [4]:
// any gain with V(e+) <= V(e) has the property, and the one of the analytic center of that
// inequality with P <= I is taken, which is unique.
//
// Syntax:
//           Amplification r = priv_least_amplification(A, C, E, F, Q, L);
//           Tensor L = priv_observe_gain_nom_g(d);
//           Tensor L = priv_observe_gain_h_inf_g(d);
//
// Inputs:
//           A - state matrix (n, n)
//           C - output matrix (p, n)
//           E - disturbance matrix (n, m)
//           F - noise matrix (p, q)
//           Q - positive definite matrix (n, n)
//           L - a given gain (n, p), or none: the best one is found
//           d - the matrices A and C and the sets W and V (zonotopes)
//
// Outputs:
//           r - the gain L, the matrix P and the factor g
//           L - the gain (n, p)
//
// See also: observe, priv_observe_gain_p_rad, priv_observe_eso_interval
//
// References:
//    [1] W. Tang, Z. Wang, Y. Wang, T. Raissi, Y. Shen. "Interval estimation methods for
//        discrete-time linear time-invariant systems", IEEE TAC 64(11), 2019, pp. 4717-4724.
//    [2] N. Loukkas, J. J. Martinez, N. Meslem. "Set-membership observer design based on
//        ellipsoidal invariant sets", IFAC-PapersOnLine 50(1), 2017, pp. 6471-6476.
//    [3] J. J. Martinez, N. Loukkas, N. Meslem. "H-infinity set-membership observer design for
//        discrete-time LPV systems", International Journal of Control 93(10), 2020, pp. 2314-2325.
//    [4] Y. Wang, V. Puig, G. Cembrano. "Set-membership approach and Kalman observer based on
//        zonotopes for discrete-time descriptor systems", Automatica 93, 2018, pp. 435-443.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_NomG.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_HinfG.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The optimal answer, or an error that names what the system lacks.
SemidefProgResult aux_solved(const SemidefProg &p) {
    SemidefProgResult r = semidefprog(p);
    if (r.status == SemidefProgResult::Status::not_solved) {
        CORA_FAIL(Error::solver_issue,
                  std::string("the solver found no gain of the accuracy it promises; give one"));
    }
    if (r.status != SemidefProgResult::Status::optimal) {
        CORA_FAIL(Error::solver_issue,
                  std::string("no gain makes the estimation error contract: is (A, C) detectable? "
                              "Give another gain"));
    }
    return r;
}

/// The matrices of the error recursion.
struct ErrorSystem {
    Tensor A, C, E, F;
};

/// The least amplification for Q = I.
Amplification aux_least(const ErrorSystem &e, const std::optional<Tensor> &L) {
    // the variables P, Y = P L (unless L is given) and g
    const int64_t n = e.A.shape()[0], p = e.C.shape()[0], m = e.E.shape()[1], q = e.F.shape()[1];
    SemidefVariables v(e.A, n * (n + 1) / 2 + (L ? 0 : n * p) + 1);
    const Tensor P = v.symmetric(n), Y = L ? P.matmul(*L) : v.matrix(n, p), g = v.scalar();
    // the matrix inequality (Schur complement)
    const Tensor PA = P.matmul(e.A) - Y.matmul(e.C);
    const Tensor PB = Tensor::concat({P.matmul(e.E), Y.matmul(e.F)}, -1);
    const Tensor none = v.constant(e.A.zeros_like({n, m + q}));
    const Tensor inequality = block_matrix(
        {{P - v.constant(e.A.eye_like(n)), none, PA.matrix_transpose()},
         {none.matrix_transpose(), g.multiply(e.A.eye_like(m + q)), PB.matrix_transpose()},
         {PA, PB, P}});
    // the least g
    const SemidefProgResult r = aux_solved(v.minimize(g, {{inequality}}));
    const Tensor best = SemidefVariables::value(P, r);
    return {L ? *L : best.solve(SemidefVariables::value(Y, r)), best, r.fval};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Amplification priv_least_amplification(const Tensor &A, const Tensor &C, const Tensor &E,
                                       const Tensor &F, const Tensor &Q,
                                       const std::optional<Tensor> &L) {
    // 1. the coordinates R e of the error in which Q = R'R is the identity
    const Tensor R = Q.cholesky().matrix_transpose(), back = R.inv();
    const ErrorSystem e{R.matmul(A).matmul(back), C.matmul(back), R.matmul(E), F};
    // 2. the program there
    const Amplification r = aux_least(e, L ? std::optional(R.matmul(*L)) : std::nullopt);
    // 3. back
    return {back.matmul(r.L), R.matrix_transpose().matmul(r.P).matmul(R), r.g};
}

Tensor priv_observe_gain_nom_g(const ObserveData &d) {
    // 1. the variables P and Y = P L
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    SemidefVariables v(d.A, n * (n + 1) / 2 + n * p);
    const Tensor P = v.symmetric(n), Y = v.matrix(n, p);
    // 2. V(e+) <= V(e), at the analytic center with P <= I
    const Tensor PA = P.matmul(d.A) - Y.matmul(d.C);
    const Tensor inequality = block_matrix({{P, PA.matrix_transpose()}, {PA, P}});
    // 3. the program
    const SemidefProgResult r =
        aux_solved(v.minimize({}, {{inequality, 1.0}, {v.constant(d.A.eye_like(n)) - P}}));
    // 4. the gain P^-1 Y
    return SemidefVariables::value(P, r).solve(SemidefVariables::value(Y, r));
}

Tensor priv_observe_gain_h_inf_g(const ObserveData &d) {
    // 1. the generators of the disturbance and of the noise
    const int64_t n = d.A.shape()[0], p = d.C.shape()[0];
    const Tensor E = priv_observe_columns(d.W, d.A, n, "W");
    const Tensor F = priv_observe_columns(d.V, d.A, p, "V");
    // 2. the gain of least amplification for Q = I
    return priv_least_amplification(d.A, d.C, E, F, d.A.eye_like(n), std::nullopt).L;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
