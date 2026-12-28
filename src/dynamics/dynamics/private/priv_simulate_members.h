// priv_simulate_members - the simulation of a parametric system, one member system per run
//
// One parameter vector for all runs simulates them at once; a row of parameters per run simulates
// each run with a member of its own. The parameters are checked here for every parametric system.
//
// Syntax:
//           Trajectory T = priv_simulate_members(problem, p, member);
//           Trajectory T = priv_simulate_random_members(sys, problem, p, rng);
//           priv_check_parameter(problem, q);
//           priv_check_random(sys, problem, uses, num_samples);
//
// Inputs:
//           problem - the simulation problem, or for random runs the problem of reach
//           p - the parameters of all runs (q) or one row per run (N, q)
//           member - the system of a parameter vector (q)
//           sys - the parametric system
//           rng - the random number generator
//           q - the number of parameters
//           uses - the fields of the problem that the system uses
//           num_samples - the number of runs
//
// Outputs:
//           T - the trajectories, one per start point
//
// See also: LinParamSys::simulate, NonlinParamSys::simulate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA simulates one run per call

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The trajectories of the systems member(p) from the start points of the problem.
template <class Member>
Trajectory priv_simulate_members(const SimulationProblem &problem, const Tensor &p,
                                 const Member &member) {
    SimulationProblem run = problem;
    run.parameter = std::nullopt;
    // one member for all runs
    if (p.ndim() == 1) {
        return member(p).simulate(run);
    }
    // else a member per run, with the input of the run
    std::vector<Trajectory> runs;
    runs.reserve(std::size_t(p.size(0)));
    for (int64_t i = 0; i < p.size(0); ++i) {
        run.initial_state = problem.initial_state.slice(0, i, i + 1);
        if (problem.input && problem.input->ndim() == 2 && problem.input->size(0) > 1) {
            run.input = problem.input->slice(0, i, i + 1);
        }
        runs.push_back(member(p.slice(0, i, i + 1).squeeze(0)).simulate(run));
    }
    return Trajectory::concat(runs);
}

/// The runs of sys from random points of the sets of the problem, one row of p (N, q) per run.
template <class Sys>
Trajectory priv_simulate_random_members(const Sys &sys, const ReachProblem<sets::Set> &problem,
                                        const Tensor &p, Rng &rng) {
    const int64_t N = p.size(0);
    SimulationProblem sampled{.initial_state = (*problem.initial_set)->rand_point(N, rng),
                              .t_final = problem.t_final};
    if (problem.input_set) {
        sampled.input = problem.input_set->rand_point(N, rng);
    }
    sampled.parameter = p;
    return sys.simulate(sampled);
}

/// Raises if the parameters of the problem, where it has some, are not one vector (q) or a row per
/// start point.
inline void priv_check_parameter(const SimulationProblem &problem, int64_t q) {
    const std::optional<Tensor> &p = problem.parameter;
    if (!p) {
        return;
    }
    const Tensor &x = problem.initial_state;
    const bool rows = p->ndim() == 2 && x.ndim() == 2 && p->size(0) == x.size(0);
    if (!((p->ndim() == 1 || rows) && p->size(-1) == q)) {
        CORA_FAIL(Error::dimension_mismatch, "parameter must be one vector (" + std::to_string(q) +
                                                 ") or a row per start point");
    }
}

/// Raises if the problem or the number of random runs does not fit the system.
template <class Sys>
void priv_check_random(const Sys &sys, const ReachProblem<sets::Set> &problem, Uses uses,
                       int64_t num_samples) {
    reject_unused(problem, uses);
    if (!problem.initial_set || num_samples < 1) {
        CORA_FAIL(Error::wrong_value, std::string("needs an initial_set and at least one sample"));
    }
    if ((sys.input_dim() > 0) != problem.input_set.has_value()) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("needs an input_set if and only if the system has inputs"));
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
