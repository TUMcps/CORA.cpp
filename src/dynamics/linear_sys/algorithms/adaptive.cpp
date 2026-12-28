// adaptive - the algorithm "adaptive" of LinearSys::reach
//
// The output sets by the steps of the verification (priv_reach_adaptive_sound): a step is halved
// until the error of its sets fits into the bound, and the next one doubles where there is room
// [1]. The error counts all that a set is larger than the exact one, a Euclidean distance in the
// space of the outputs. The products of the steps are rounded to nearest, which no term of the sets
// accounts for (about 1e-15 relative to them): the result is not marked as proven. The terms c, D,
// k and E are part of the inputs and of V.
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a linear system, in double precision, not a batch
//           problem - initial_set, input_set (needs B), noise_set and t_final
//           alg - error: the bound, positive
//
// Outputs:
//           R.time_interval - the output sets over the steps
//           R.time_point - the output sets at the times of R.time
//           R.time - the times 0 = t_0 < t_1 < ... = t_final of the steps, which differ in size
//
// See also: adaptive.h, LinearSys::reach, LinearSys::verify
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/adaptive.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The finest level of the steps: t_final / 2^30.
constexpr int kLevels = 30;

/// The zonotope of a set of the steps, its box as generators, plus the noise.
Zonotope aux_zonotope(const VerifyZono &Z, const Tensor &like,
                      const std::optional<Zonotope> &noise) {
    const std::size_t n = Z.c.size();
    std::vector<double> rows;
    int64_t m = 0;
    for (const std::vector<double> &g : Z.G) {
        rows.insert(rows.end(), g.begin(), g.end());
        ++m;
    }
    for (std::size_t i = 0; i < Z.r.size(); ++i) {
        if (Z.r[i] != 0) {
            std::vector<double> side(n, 0.0);
            side[i] = Z.r[i];
            rows.insert(rows.end(), side.begin(), side.end());
            ++m;
        }
    }
    const Zonotope R(Tensor::like(like, Z.c, {int64_t(n)}),
                     Tensor::like(like, rows, {m, int64_t(n)}));
    return noise ? R + *noise : R;
}

/// The initial set as a set of the steps.
VerifyZono aux_initial(const VerifyZonoSystem &S) {
    VerifyZono Z{S.x0, {}, std::vector<double>(std::size_t(S.n), 0.0)};
    for (int64_t j = 0; j < S.m; ++j) {
        std::vector<double> g(std::size_t(S.n));
        for (int64_t i = 0; i < S.n; ++i) {
            g[std::size_t(i)] = S.G0[std::size_t(i * S.m + j)];
        }
        Z.G.push_back(g);
    }
    return Z;
}

/// The system and its sets on the host; without an input set the input is zero.
VerifyZonoSystem aux_system(const LinearSys &sys, const ReachProblem<> &problem) {
    const Zonotope &X0 = *problem.initial_set;
    const int64_t m = sys.input_dim();
    const Zonotope none(X0.center().zeros_like({m}), X0.center().zeros_like({0, m}));
    return priv_verify_zono_system(sys, X0, problem.input_set.value_or(none));
}

/// The steps whose sets are at most `error` from the exact ones.
std::vector<AdaptiveSoundStep> aux_steps(VerifyZonotopeStepper &stepper, double t_final,
                                         double error) {
    std::optional<std::vector<AdaptiveSoundStep>> steps = priv_reach_adaptive_sound(
        stepper, {.t_final = t_final, .error = error, .levels = kLevels, .skip = {}});
    if (!steps) {
        CORA_FAIL(Error::special_error, "no step size keeps the error of the sets below " +
                                            std::to_string(error) + "; choose a larger error");
    }
    return std::move(*steps);
}

/// The reachable set of the steps, with the noise of the outputs.
ReachSet<> aux_sets(const VerifyZonotopeStepper &stepper,
                    const std::vector<AdaptiveSoundStep> &steps, const ReachProblem<> &problem) {
    const Tensor &like = problem.initial_set->center();
    const std::optional<Zonotope> &V = problem.noise_set;
    ReachSet<> R;
    R.time.push_back(0.0);
    R.time_point.push_back(aux_zonotope(stepper.output(aux_initial(stepper.system())), like, V));
    for (const AdaptiveSoundStep &step : steps) {
        R.time.push_back(problem.t_final * std::ldexp(double(step.start + step.width), -kLevels));
        R.time_interval.push_back(aux_zonotope(step.sets->first, like, V));
        R.time_point.push_back(aux_zonotope(step.sets->second, like, V));
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void Adaptive::check(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the steps read one system in double precision
    const char *obstacle =
        priv_standard_sound_obstacle(sys, *problem.initial_set, problem.input_set);
    // 2. there is no other version of them
    if (obstacle != nullptr) {
        CORA_FAIL(Error::not_supported, std::string("the algorithm 'adaptive' does not take ") +
                                            obstacle + "; use 'standard'");
    }
}

ReachSet<> Adaptive::run(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the terms c and E are inputs here
    priv_require_canonical(sys);
    // 2. the steps of the system
    VerifyZonotopeStepper stepper(aux_system(sys, problem));
    priv_verify_attach_weight(stepper, problem.t_final);
    // 3. the steps within the error bound
    const std::vector<AdaptiveSoundStep> steps = aux_steps(stepper, problem.t_final, error);
    // 4. the sets at the start, over each step and at its end
    return aux_sets(stepper, steps, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
