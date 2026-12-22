// test_linear_sys_reach_adaptive_property - the adaptive reach sets enclose the exact outputs
//
// The adaptive algorithm of [1] on sound steps (priv_reach_adaptive_sound) returns, per step,
// output sets over the step and at its end whose distance to the exact ones is bounded by its
// error. On seeded random stable systems with an initial set, an uncertain input set and a constant
// offset, with and without an output matrix: the steps tile the cells of the horizon with sizes T /
// 2^i, aligned to their size; every error is within the bound; and the exact output y = C x(t), of
// sampled start points under constant inputs of the set, held by matrix exponential, lies in the
// set at the end of the step and in the one over it. A smaller bound does not make the steps fewer.
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", TAC, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: contDynamics/@linearSys/private/priv_reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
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

constexpr double kFinal = 1.0; ///< the horizon
constexpr int kLevels = 20;    ///< the finest level of the grid

/// A random stable system with its initial set and input set in the state space.
struct Case {
    Tensor A;
    Zonotope R0;
    Tensor GU, u_trans;
    std::optional<Tensor> C;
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
    return {sys.A(), Zonotope(R0.center(), R0.generators() * 0.4), GU, u_trans, C};
}

/// The output (p) of the column x.
Tensor output(const Case &c, const Tensor &x) {
    return c.C ? c.C->matmul(x).squeeze(-1) : x.squeeze(-1);
}

/// The steps of the algorithm for the bound.
std::vector<AdaptiveSoundStep> reach(const Case &c, double bound) {
    VerifyZonoSystem S;
    S.A = c.A;
    S.n = S.k = c.A.shape()[0];
    S.x0 = c.R0.center().data();
    S.m = c.R0.nr_generators();
    S.G0 = c.R0.generators().matrix_transpose().data();
    // the input is one of the state space, the output the state without C
    S.B = Tensor::eye(S.n).data();
    S.uc = c.u_trans.data();
    S.p = c.GU.shape()[1];
    S.GU = c.GU.data();
    S.q = c.C ? c.C->shape()[0] : S.n;
    S.C = c.C ? c.C->data() : S.B;
    VerifyZonotopeStepper stepper(S);
    // a non-normal A grows the scaled rounding errors: a Lyapunov weight, as verify has
    const SparseMatrix A = SparseMatrix::from_dense(c.A);
    const LyapunovWeight w = priv_lyapunov_solve(A, LyapunovMethod::schur);
    if (!w.P.empty() && priv_lyapunov_certificate(A, w.P, w.L, w.a).ok) {
        stepper.set_weight(w.P, w.L, w.a);
    }
    AdaptiveSoundOptions options;
    options.t_final = kFinal;
    options.error = bound;
    options.levels = kLevels;
    return priv_reach_adaptive_sound(stepper, options).value_or(std::vector<AdaptiveSoundStep>());
}

/// An output set as a zonotope: its generators and the box of its radii.
Zonotope as_zonotope(const VerifyZono &Z) {
    const auto q = int64_t(Z.c.size());
    std::vector<double> rows;
    for (const std::vector<double> &g : Z.G) {
        rows.insert(rows.end(), g.begin(), g.end());
    }
    for (int64_t i = 0; i < q; ++i) {
        std::vector<double> e(size_t(q), 0.0);
        e[size_t(i)] = Z.r[size_t(i)];
        rows.insert(rows.end(), e.begin(), e.end());
    }
    return {Tensor::from_data(Z.c, {q}), Tensor::from_data(rows, {int64_t(rows.size()) / q, q})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 8; ++rep) {
        const int64_t n = 2 + rep % 3;
        const Case c = random_case(rng, n, rep % 2 == 1);
        const double bound = 0.3 * (1 + double(rep % 3));
        const std::vector<AdaptiveSoundStep> R = reach(c, bound);
        const std::string w = "system " + std::to_string(rep) + ": ";
        // 1. the steps tile the horizon on aligned cells, the errors are within the bound
        int64_t at = 0;
        bool tiled = !R.empty(), errors = true;
        for (const AdaptiveSoundStep &s : R) {
            tiled = tiled && s.start == at && s.width > 0 && s.start % s.width == 0 && s.sets &&
                    s.dt == std::ldexp(kFinal * double(s.width), -kLevels);
            errors = errors && s.error >= 0 && s.error <= bound && s.error_end <= bound;
            at += s.width;
        }
        check(tiled && at == int64_t(1) << kLevels, w + "the steps tile the horizon");
        check(errors, w + "every error is within the bound");
        // 2. the exact outputs of sampled start points and constant inputs lie in the sets
        const int N = 6;
        const Tensor X0 = c.R0.rand_point(N, "standard", rng).matrix_transpose();
        bool at_end = true, inside = true;
        for (int j = 0; j < N; ++j) {
            const Tensor x0 = X0.slice(-1, j, j + 1);
            const Tensor beta = Tensor::from_data(rng.uniform(2, -1.0, 1.0), {2, 1});
            const Tensor input = c.u_trans + c.GU.matmul(beta);
            for (const AdaptiveSoundStep &s : R) {
                if (!s.sets) {
                    continue;
                }
                const Zonotope over = as_zonotope(s.sets->first), end = as_zonotope(s.sets->second);
                const double t0 = std::ldexp(kFinal * double(s.start), -kLevels);
                for (const double f : {0.0, 0.3, 0.7, 1.0}) {
                    const Tensor y = output(c, exact_state(c.A, x0, input, t0 + f * s.dt));
                    inside = inside && over.contains(y, "exact", 1e-7).all();
                    at_end = at_end && (f < 1.0 || end.contains(y, "exact", 1e-7).all());
                }
            }
        }
        check(at_end, w + "the exact outputs at the end of every step are in its set there");
        check(inside, w + "the exact outputs over every step are in its set over the step");
        // 3. a smaller bound does not make the steps fewer
        check(reach(c, bound / 4).size() >= R.size(),
              w + "a smaller bound does not make the steps fewer");
    }
    return test::finish("linear_sys reach_adaptive property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
