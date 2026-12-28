// simulate - runs of a linear system driven by white noise
//
//           x(t + h) = e^(A h) x(t) + int_0^h e^(A s) ds B u + v, v of the law N(0, N(h))
//
// The states at the sampling times have the exact law for every step h, as v has the covariance
// N(h) of the noise over the step. simulate starts at the points of the problem, simulate_random at
// random points of the initial laws, with one constant random input per run.
//
// Syntax:
//           Trajectory T = sys.simulate(problem);
//           Trajectory T = sys.simulate(problem, alg, rng);
//           Trajectory T = sys.simulate_random(problem, num_samples);
//           Trajectory T = sys.simulate_random(problem, num_samples, alg);
//           Trajectory T = sys.simulate_random(problem, num_samples, alg, rng);
//
// Inputs:
//           sys - a linear system driven by white noise, of dimension n
//           problem - the simulation problem, or for simulate_random the problem of reach:
//             initial_state - the start points, rows (N, n)
//             input - the constant input: rows (N, m) or one vector (m); none: 0
//             t_final - the time horizon, positive
//           alg - the sampling step; optional, default: a hundredth of t_final
//           rng - the random number generator; optional, default: a fresh Rng(kSeed)
//           num_samples - the number of runs, at least 1
//
// Outputs:
//           T - the trajectories, one per start point
//
// See also: noise_covariance, reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/algorithms/exact_noise.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The runs ----------------------------------------------------------------------------------------

/// The maps of a step on rows: x' = x flow + u input + z noise, z of the law N(0, I).
struct StepMaps {
    Tensor flow, input, noise;
};

/// The maps of a step of size h.
StepMaps aux_step_maps(const LinProbSys &sys, double h) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    // the exponential of [A B; 0 0] h is [e^(A h), its integral times B; 0 I]
    const Tensor B = sys.B() ? *sys.B() : sys.A().zeros_like({n, 0});
    const Tensor top = Tensor::concat({sys.A(), B}, 1);
    const Tensor E =
        (Tensor::concat({top, top.zeros_like({m, n + m})}, 0) * h).expm().slice(0, 0, n);
    // the rows of the noise are the generators of its covariance
    const Tensor N = sys.noise_covariance(h);
    const ProbZonotope law =
        ProbZonotope::from_covariance(Zonotope(N.zeros_like({n}), N.zeros_like({0, n})), N);
    return {E.slice(1, 0, n).matrix_transpose(), E.slice(1, n, n + m).matrix_transpose(),
            law.generators()};
}

/// The runs with the draws of a fresh generator Rng(kSeed): the same at each call.
Trajectory aux_seeded(const LinProbSys &sys, const ReachProblem<ProbZonotope> &problem,
                      int64_t num_samples, const alg::ExactNoise &alg) {
    Rng rng(kSeed);
    return sys.simulate_random(problem, num_samples, alg, rng);
}

/// The points of the runs at every step, rows (N, n).
std::vector<Tensor> aux_runs(const StepMaps &maps, const SimulationProblem &problem, int steps,
                             Rng &rng) {
    const int64_t N = problem.initial_state.size(0), n = problem.initial_state.size(1);
    // the inputs as rows, one for all runs or one each
    std::optional<Tensor> u = problem.input;
    if (u && u->ndim() == 1) {
        u = u->expand_dims(0);
    }
    std::vector<Tensor> x{problem.initial_state};
    x.reserve(std::size_t(steps) + 1);
    for (int k = 0; k < steps; ++k) {
        const Tensor z =
            Tensor::like(x[0], rng.normal(std::size_t(N * n), 1.0), {N, n}).matmul(maps.noise);
        const Tensor flown = x.back().matmul(maps.flow) + z;
        x.push_back(u ? flown + u->matmul(maps.input) : flown);
    }
    return x;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinProbSys::simulate are wrong.
void aux_check_inputs(const LinProbSys &self, const SimulationProblem &problem,
                      const alg::ExactNoise &alg) {
    validate_options(alg, problem);
    reject_unused(problem);
    const Tensor &x = problem.initial_state;
    if (!(x.defined() && x.ndim() == 2 && x.size(1) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "initial_state must be rows of the " + std::to_string(self.dim()) + " states");
    }
    const std::optional<Tensor> &u = problem.input;
    if (u && !(u->size(-1) == self.input_dim() && (u->ndim() == 1 || u->size(0) == x.size(0)))) {
        CORA_FAIL(Error::dimension_mismatch, "input must be one vector of the " +
                                                 std::to_string(self.input_dim()) +
                                                 " inputs or a row per start point");
    }
    if (!(std::isfinite(problem.t_final) && problem.t_final > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be finite and positive, got " + std::to_string(problem.t_final));
    }
}

/// Raises if the inputs of LinProbSys::simulate_random are wrong.
void aux_check_inputs(const LinProbSys &self, const ReachProblem<ProbZonotope> &problem,
                      int64_t num_samples) {
    reject_unused(problem, Uses::nothing);
    if (!problem.initial_set || num_samples < 1) {
        CORA_FAIL(Error::wrong_value, std::string("needs an initial_set and at least one sample"));
    }
    if (problem.input_set && problem.input_set->dim() != self.input_dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the input_set must be a set of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinProbSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. a fresh generator
    Rng rng(kSeed);
    // 2. the runs with the default options
    return simulate(problem, alg::ExactNoise{}, rng);
}

Trajectory LinProbSys::simulate(const SimulationProblem &problem, const alg::ExactNoise &alg,
                                Rng &rng) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the number of steps, and their size, which reaches the horizon
    const double wanted = alg.time_step > 0 ? alg.time_step : problem.t_final / 100;
    const int steps = priv_num_steps(problem.t_final, wanted);
    const double h = problem.t_final / steps;
    // 2. the maps of a step, of rows of states and of inputs, and of the noise
    const StepMaps maps = aux_step_maps(*this, h);
    // 3. the runs
    return Trajectory::from_points(aux_runs(maps, problem, steps, rng), {}, h);
}

Trajectory LinProbSys::simulate_random(const ReachProblem<ProbZonotope> &problem,
                                       int64_t num_samples, const alg::ExactNoise &alg,
                                       Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, num_samples);
    }

    // 1. the start points
    SimulationProblem sampled{.initial_state =
                                  problem.initial_set->rand_point(num_samples, "standard", rng),
                              .t_final = problem.t_final};
    // 2. the inputs
    if (problem.input_set) {
        sampled.input = problem.input_set->rand_point(num_samples, rng);
    }
    // 3. the runs
    return simulate(sampled, alg, rng);
}

Trajectory LinProbSys::simulate_random(const ReachProblem<ProbZonotope> &problem,
                                       int64_t num_samples, const alg::ExactNoise &alg) const {
    // 1. the runs
    return aux_seeded(*this, problem, num_samples, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
