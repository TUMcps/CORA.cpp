// simulate - trajectories of a linear parametric system for matrices of its set
//
// Every run follows x' = A(p) x + B u + c with constant parameters p, exactly
// (LinearSys::simulate). simulate takes the parameters of the problem and draws them where it has
// none; simulate_random draws the start points, the inputs and one parameter vector per run. Such a
// run is one of a system with varying parameters as well.
//
// Syntax:
//           Trajectory T = sys.simulate(problem);
//           Trajectory T = sys.simulate_random(problem, num_samples);
//           Trajectory T = sys.simulate_random(problem, num_samples, rng);
//
// Inputs:
//           sys - a linear parametric system whose set A has h generators
//           problem - the simulation problem, or for simulate_random the problem of reach:
//             initial_state - the start points, rows (N, n)
//             input - the constant input: rows (N, m) or one vector (m), if the system has inputs
//             parameter - the parameters in [-1, 1]: one vector (h), a row per run (N, h), or none
//             t_final - the time horizon, positive
//           num_samples - the number of runs, at least 1
//           rng - the random number generator; default: a fresh Rng(kSeed)
//
// Outputs:
//           T - the trajectories, one per start point
//
// See also: at, LinearSys::simulate, reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/private/priv_simulate_members.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// N random parameter vectors of the system as rows (N, h).
Tensor aux_random_parameters(const LinParamSys &sys, int64_t N, Rng &rng) {
    const int64_t h = sys.A().nr_generators();
    const std::vector<double> draws = rng.uniform(std::size_t(N * h), -1.0, 1.0);
    return Tensor::like(sys.c(), draws, {N, h});
}


/// The runs with the draws of a fresh generator Rng(kSeed): the same at each call.
Trajectory aux_seeded(const LinParamSys &sys, const ReachProblem<sets::Set> &problem,
                      int64_t num_samples) {
    Rng rng(kSeed);
    return sys.simulate_random(problem, num_samples, rng);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::simulate_random are wrong.
void aux_check_inputs(const LinParamSys &self, const ReachProblem<sets::Set> &problem,
                      int64_t num_samples) {
    priv_check_random(self, problem, Uses::nothing, num_samples);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinParamSys::simulate_impl(const SimulationProblem &problem) const {
    // 1. the parameters of the problem fit the start points and the set
    priv_check_parameter(problem, A_.nr_generators());
    // 2. they are given, else one draw for all runs
    Rng rng(kSeed);
    const Tensor p =
        problem.parameter ? *problem.parameter : aux_random_parameters(*this, 1, rng).squeeze(0);
    // 3. the runs of the matrices
    return priv_simulate_members(problem, p, [this](const Tensor &q) { return at(q); });
}

Trajectory LinParamSys::simulate_random(const ReachProblem<sets::Set> &problem, int64_t num_samples,
                                        Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, num_samples);
    }

    // 1. the parameters of every run
    const Tensor p = aux_random_parameters(*this, num_samples, rng);
    // 2. the runs from random points of the sets
    return priv_simulate_random_members(*this, problem, p, rng);
}

Trajectory LinParamSys::simulate_random(const ReachProblem<sets::Set> &problem,
                                        int64_t num_samples) const {
    // 1. the runs
    return aux_seeded(*this, problem, num_samples);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
