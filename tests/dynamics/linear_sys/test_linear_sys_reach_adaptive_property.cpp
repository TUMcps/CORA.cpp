// test_linear_sys_reach_adaptive_property - the adaptive reach sets enclose the exact outputs
//
// The adaptive algorithm [1] returns, per step, output sets over the step and at its start whose
// distance to the exact ones stays below the error margin. On seeded random stable systems with
// an initial set, an uncertain input set and a constant offset, with and without an output
// matrix: the steps tile [0, t_final] with positive lengths; every step error is below the
// margin (the bookkeeping is consistent); and the exact output y = C x(t), of sampled start
// points under constant inputs of the set, held by matrix exponential, lies in the set of the
// step at its start, at its end and in between (the time-interval set). A smaller margin does
// not make the steps fewer.
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", TAC, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@linearSys/private/priv_reach_adaptive.m
// PROPERTY: coracpp/global/lin_error_bound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The state (n, 1) at t of x' = A x + w from the column x0, by the matrix exponential of [A w; 0
/// 0].
Tensor exact_state(const Tensor &A, const Tensor &x0, const Tensor &w, double t) {
    const int64_t n = A.shape()[0];
    const Tensor top = Tensor::concat({A, w}, -1);
    const Tensor M = Tensor::concat({top, A.zeros_like({1, n + 1})}, -2);
    const Tensor start = Tensor::concat({x0, A.ones_like({1, 1})}, -2);
    return (M * t).expm().matmul(start).slice(-2, 0, n);
}

/// A random stable system with the sets of the adaptive algorithm.
struct Case {
    Tensor A;
    AdaptiveParams params;
};

Case random_case(Rng &rng, int64_t n, bool with_output) {
    const LinearSys sys = LinearSys::generate_random(rng, n, 1, 1);
    const Zonotope R0 = Zonotope::generate_random(rng, n, std::nullopt, 3);
    const Tensor GU = Tensor::from_data(rng.uniform(size_t(n * 2), -0.3, 0.3), {n, 2});
    const Tensor u_trans = Tensor::from_data(rng.uniform(size_t(n), -0.5, 0.5), {n, 1});
    std::optional<Tensor> C;
    if (with_output) {
        C = Tensor::from_data(rng.uniform(size_t(2 * n), -1.0, 1.0), {2, n});
    }
    return {sys.A(), {Zonotope(R0.center(), R0.generators() * 0.4), GU, u_trans, C, 1.0}};
}

/// The output (p) of the column x.
Tensor output(const Case &c, const Tensor &x) {
    return c.params.C ? c.params.C->matmul(x).squeeze(-1) : x.squeeze(-1);
}

/// The result of the algorithm for the margin.
AdaptiveResult reach(const Case &c, double margin) {
    TaylorLinSys taylor(c.A);
    AdaptiveSaveData save;
    return priv_reach_adaptive(taylor, c.params, {VerifyTime({{0, c.params.t_final}})}, margin,
                               false, save);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 8; ++rep) {
        const int64_t n = 2 + rep % 3;
        const Case c = random_case(rng, n, rep % 2 == 1);
        const double margin = 0.3 * (1 + double(rep % 3));
        const AdaptiveResult R = reach(c, margin);
        const std::string w = "system " + std::to_string(rep) + ": ";
        // 1. the steps tile the horizon, the errors are below the margin
        const size_t K = R.time_interval.size();
        check(K > 0 && R.time.size() == K + 1 && R.time.front() == 0.0 &&
                  std::abs(R.time.back() - c.params.t_final) < 1e-9,
              w + "the steps tile the horizon");
        bool increasing = true, errors = R.internal_checks_ok;
        for (size_t k = 0; k < K; ++k) {
            increasing = increasing && R.time[k + 1] > R.time[k];
            errors = errors && R.time_interval_error[k] <= margin * (1 + 1e-9) &&
                     R.time_interval_error[k] >= 0;
        }
        check(increasing, w + "the step sizes are positive");
        check(errors, w + "every error is below the margin and the bookkeeping is consistent");
        // 2. the exact outputs of sampled start points and constant inputs lie in the sets
        const int N = 6;
        const Tensor X0 = c.params.R0.rand_point(N, "standard", rng).matrix_transpose();
        bool at_start = true, inside = true;
        for (int j = 0; j < N; ++j) {
            const Tensor x0 = X0.slice(-1, j, j + 1);
            const Tensor beta = Tensor::from_data(rng.uniform(2, -1.0, 1.0), {2, 1});
            const Tensor input = c.params.u_trans + c.params.GU.matmul(beta);
            for (size_t k = 0; k < K && R.time_interval[k] && R.time_point[k]; ++k) {
                const double t0 = R.time[k], t1 = R.time[k + 1];
                at_start = at_start &&
                           R.time_point[k]
                               ->contains(output(c, exact_state(c.A, x0, input, t0)), "exact", 1e-7)
                               .all();
                for (const double s : {0.0, 0.3, 0.7, 1.0}) {
                    const Tensor y = output(c, exact_state(c.A, x0, input, t0 + s * (t1 - t0)));
                    inside = inside && R.time_interval[k]->contains(y, "exact", 1e-7).all();
                }
            }
        }
        check(at_start, w + "the exact outputs at the start of every step are in its point set");
        check(inside, w + "the exact outputs over every step are in its interval set");
        // 3. a smaller margin does not make the steps fewer
        check(reach(c, margin / 4).time_interval.size() >= K,
              w + "a smaller margin does not make the steps fewer");
    }
    return test::finish("linear_sys reach_adaptive property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
