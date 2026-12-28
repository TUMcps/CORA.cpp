// priv_observe_gain_p_rad - the gains of PRad-A to PRad-E, of least P-radius
//
// With the estimation error e, the disturbance w = E b and the noise v = F c (|b|, |c| <= 1 entry
// by entry) the observers obey
//
//           e+ = (I - L C)(A e + E b) - L F c   (PRad-A to PRad-D, a cut after the prediction),
//           e+ = (A - L C) e + E b - L F c      (PRad-E, no cut).
//
// If V(e) = e'P e satisfies V(e+) <= r V(e) + b'S b + c'T c, then V stays below s / (1 - r), s the
// largest b'S b + c'T c. With Y = P L this is a matrix inequality in P, Y, S and T for a fixed rate
// r. For P >= I the ball of the squared radius s / (1 - r) holds the errors: s is minimized for
// each rate, and the rate is found by a golden-section search. The observers differ in S and T:
//
//           PRad-B, PRad-E   S = s E'E,        T = s F'F         [1], [4]
//           PRad-C           S, T diagonal, s the sum of both    [2]
//           PRad-D           S = s / 2 I,      T = s / 2 I       [3]
//
// PRad-A takes the gain of PRad-B for one output after the other.
//
// Syntax:
//           Tensor L = priv_observe_gain_p_rad(d, rule);
//           Tensor L = priv_observe_gain_p_rad_a(d);
//
// Inputs:
//           d - the matrices A and C and the sets W and V (zonotopes)
//           rule - the observer
//
// Outputs:
//           L - the gain (n, p)
//
// See also: observe, priv_observe_gain_h_inf
//
// References:
//    [1] V. T. H. Le, C. Stoica, T. Alamo, E. F. Camacho, D. Dumur. "Zonotope-based set-membership
//        estimation for multi-output uncertain systems", ISIC 2013, pp. 212-217.
//    [2] Y. Wang, T. Alamo, V. Puig, G. Cembrano. "A distributed set-membership approach based on
//        zonotopes for interconnected systems", CDC 2018, pp. 668-673.
//    [3] Y. Wang, Z. Wang, V. Puig, G. Cembrano. "Zonotopic set-membership state estimation for
//        discrete-time descriptor LPV systems", IEEE TAC 64(5), 2019, pp. 2092-2099.
//    [4] Y. Wang, M. Zhou, V. Puig, G. Cembrano, Z. Wang. "Zonotopic fault detection observer with
//        H- performance", CCC 2017, pp. 7230-7235.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadA.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadB.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadC.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadD.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadE.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The error ---------------------------------------------------------------------------------------

/// The matrices of the error recursion: E (n, m) and F (p, q) hold one direction per column.
struct ErrorSystem {
    Tensor A, C, E, F;
};

/// An orthonormal basis of the span of the columns of G, at least one column: as |E b|^2 weighs
/// the disturbance in PRad-B and PRad-E, w = E b itself in that basis is the variable there.
Tensor aux_basis(const Tensor &G) {
    return G.svd()[0].slice(1, 0, std::max<int64_t>(1, G.matrix_rank()));
}

/// The error system of the data for the rule.
ErrorSystem aux_system(const ObserveData &d, PRadRule rule) {
    const Tensor E = priv_observe_columns(d.W, d.A, d.A.shape()[0], "W"),
                 F = priv_observe_columns(d.V, d.A, d.C.shape()[0], "V");
    const bool basis = rule == PRadRule::b || rule == PRadRule::e;
    return {d.A, d.C, basis ? aux_basis(E) : E, basis ? aux_basis(F) : F};
}

/// The bounds S and T of the rule as affine matrices, and the affine s of their largest value.
struct Weights {
    Tensor S, T, s;
};

/// The number of variables of the weights of the rule.
int64_t aux_weight_count(const ErrorSystem &e, PRadRule rule) {
    return rule == PRadRule::c ? e.E.shape()[1] + e.F.shape()[1] : 1;
}

Weights aux_weights(SemidefVariables &v, const ErrorSystem &e, PRadRule rule) {
    const int64_t m = e.E.shape()[1], q = e.F.shape()[1];
    if (rule == PRadRule::c) {
        const Tensor S = v.matrix(1, m), T = v.matrix(1, q);
        return {S.multiply(e.A.eye_like(m)), T.multiply(e.A.eye_like(q)),
                S.sum(-1, true) + T.sum(-1, true)};
    }
    const Tensor s = v.scalar();
    const double share = rule == PRadRule::d ? 0.5 : 1.0;
    return {s.multiply(e.A.eye_like(m) * share), s.multiply(e.A.eye_like(q) * share), s};
}


// The programs ------------------------------------------------------------------------------------

/// The least s for the rate and its gain, infinite if no gain has the rate.
std::pair<double, Tensor> aux_least(const ErrorSystem &e, PRadRule rule, double rate) {
    // 1. the variables P, Y = P L and the weights
    const int64_t n = e.A.shape()[0], p = e.C.shape()[0];
    const int64_t m = e.E.shape()[1], q = e.F.shape()[1];
    SemidefVariables v(e.A, n * (n + 1) / 2 + n * p + aux_weight_count(e, rule));
    const Tensor P = v.symmetric(n), Y = v.matrix(n, p);
    const Weights w = aux_weights(v, e, rule);
    // 2. P times the matrices of the recursion
    const Tensor cut = P - Y.matmul(e.C);
    const Tensor PA = rule == PRadRule::e ? P.matmul(e.A) - Y.matmul(e.C) : cut.matmul(e.A);
    const Tensor PE = rule == PRadRule::e ? P.matmul(e.E) : cut.matmul(e.E);
    const Tensor PF = Y.matmul(e.F);
    // 3. V(e+) <= rate V(e) + b'S b + c'T c as a matrix inequality (Schur complement)
    const auto zeros = [&](int64_t r, int64_t s) { return v.constant(e.A.zeros_like({r, s})); };
    const Tensor F = block_matrix({{P * rate, zeros(n, m), zeros(n, q), PA.matrix_transpose()},
                                   {zeros(m, n), w.S, zeros(m, q), PE.matrix_transpose()},
                                   {zeros(q, n), zeros(q, m), w.T, PF.matrix_transpose()},
                                   {PA, PE, PF, P}});
    const SemidefProgResult r =
        semidefprog(v.minimize(w.s, {{F}, {P - v.constant(e.A.eye_like(n))}, {w.s}}));
    // 4. the gain P^-1 Y
    if (r.status != SemidefProgResult::Status::optimal) {
        return {std::numeric_limits<double>::infinity(), Tensor()};
    }
    return {r.fval, SemidefVariables::value(P, r).solve(SemidefVariables::value(Y, r))};
}

/// The gain at the rate of the least s / (1 - rate), by a golden-section search; rates that no gain
/// has are the small ones.
Tensor aux_search(const ErrorSystem &e, PRadRule rule) {
    struct Trial {
        double rate, radius;
        Tensor gain;
    };
    const auto attempt = [&](double rate) -> Trial {
        const auto [s, gain] = aux_least(e, rule, rate);
        return {rate, s / (1.0 - rate), gain};
    };
    // the interval of the rate and its two inner points
    const double golden = 0.5 * (std::sqrt(5.0) - 1.0);
    double low = 0.0, high = 1.0;
    Trial left = attempt(1.0 - golden), right = attempt(golden);
    while (high - low > numerics::kObserverRate) {
        if (left.radius < right.radius) {
            high = right.rate;
            right = left;
            left = attempt(high - golden * (high - low));
        } else {
            low = left.rate;
            left = right;
            right = attempt(low + golden * (high - low));
        }
    }
    // the better one
    const Trial &best = left.radius < right.radius ? left : right;
    if (!best.gain.defined()) {
        CORA_FAIL(Error::solver_issue,
                  std::string("no gain makes the estimation error contract: is (A, C) detectable? "
                              "Give the gain"));
    }
    return best.gain;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_observe_gain_p_rad(const ObserveData &d, PRadRule rule) {
    // 1. the gain at the best rate
    return aux_search(aux_system(d, rule), rule);
}

Tensor priv_observe_gain_p_rad_a(const ObserveData &d) {
    // 1. the error system
    const ErrorSystem e = aux_system(d, PRadRule::b);
    // 2. one column per output
    std::vector<Tensor> columns;
    // 3. of a system with that output alone, with a noise in [-1, 1]
    for (int64_t i = 0; i < e.C.shape()[0]; ++i) {
        const Tensor row = e.C.slice(0, i, i + 1);
        columns.push_back(aux_search({e.A, row, e.E, e.A.ones_like({1, 1})}, PRadRule::b));
    }
    // 4. column i cuts with output i
    return Tensor::concat(columns, 1);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
