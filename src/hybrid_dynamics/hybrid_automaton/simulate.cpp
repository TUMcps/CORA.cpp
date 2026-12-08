// simulate - runs of a hybrid automaton
//
// Every run flows in its location (exactly for a linear flow) and is recorded at the multiples of
// time_step. When a step leaves the invariant, bisection finds the time the run leaves it; the
// first transition whose guard holds that point fires: the reset maps it, the run continues in the
// target for the rest of the step. A run that leaves its invariant where no guard holds it stops;
// its later points are NaN and their location -1. At most 20 jumps fit into one step.
//
// Error::dimension_mismatch is raised if initial_state has another shape, the number of start
// locations is not the number of runs, or the input has fewer rows than steps; Error::wrong_value
// if time_step is not positive, t_final is not after t_start, or a start location does not exist
// (with input checks on).
//
// Syntax:
//           traj = HA.simulate(problem);
//
// Inputs:
//           HA - a hybrid automaton with n states
//           problem - the problem: initial_state is the start state (n) or one per run (M, n);
//             start_location the location of the runs, or start_locations one per run; t_start and
//             t_final the time horizon, t_final > t_start; input the input, constant (m), or one
//             per step (K, m) or per run and step (M, K, m); time_step the sampling time of the
//             runs, default 0.01
//
// Outputs:
//           traj - the runs as a Trajectory with the states (M, 1, K + 1, n), the inputs and the
//             location of every point
//
// See also: reach, identify

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/transition/transition.h"
#include "hybrid_dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kRegionTol = numerics::kInvariantSlack;
constexpr double kGuardTol = numerics::kGuardSlack;
constexpr int kBisections = 60;   ///< the halvings of the step that find that point
constexpr int kJumpsPerStep = 20; ///< the most jumps in one step (a Zeno run stops)


// The Step ----------------------------------------------------------------------------------------

/// One step of a run of length h from x in location loc under u: the state after it and the
/// location it ends in; false if the run stops (no guard holds the point where it leaves).
bool aux_step(const HybridAutomaton &HA, Tensor &x, int64_t &loc, const std::optional<Tensor> &u,
              double h) {
    double left = h;
    for (int jumps = 0; jumps <= kJumpsPerStep; ++jumps) {
        const Location &L = HA.locations()[std::size_t(loc)];
        const Tensor end = priv_flow_step(L, x, u, left);
        if (priv_region_contains(L.invariant(), end, kRegionTol, "simulate")) {
            x = end;
            return true;
        }
        // the time the run leaves the invariant, by bisection
        double lo = 0, hi = left;
        for (int i = 0; i < kBisections; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (priv_region_contains(L.invariant(), priv_flow_step(L, x, u, mid), kRegionTol,
                                     "simulate")) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const Tensor at = priv_flow_step(L, x, u, hi);
        // the first transition whose guard holds the point fires
        const Transition *fired = nullptr;
        for (const Transition &T : L.transitions()) {
            if (priv_region_contains(T.guard(), at, kGuardTol, "simulate")) {
                fired = &T;
                break;
            }
        }
        if (!fired) {
            return false;
        }
        const std::optional<Tensor> uj = fired->reset().input_dim() > 0 ? u : std::nullopt;
        x = fired->reset().evaluate(at, uj);
        loc = fired->target();
        left -= hi;
        if (left <= 0) {
            return true;
        }
    }
    return false;
}


// The Inputs --------------------------------------------------------------------------------------

/// The input of run r at step k: none, one for all, one per step, or one per run and step.
std::optional<Tensor> aux_input(const std::optional<Tensor> &u, int64_t r, int64_t k) {
    if (!u) {
        return std::nullopt;
    }
    if (u->ndim() == 1) {
        return u;
    }
    if (u->ndim() == 2) {
        return u->slice(0, k, k + 1).squeeze(0);
    }
    return u->slice(0, r, r + 1).slice(1, k, k + 1).reshape(Shape{u->shape()[2]});
}


// Checks ------------------------------------------------------------------------------------------

/// The number of steps of the simulation.
int64_t aux_steps(const HybridSimulationProblem &problem) {
    return int64_t(
        std::ceil((problem.t_final - problem.t_start) / problem.time_step - numerics::kStepCount));
}

/// The start location of every run: the given ones, or the same one for all.
std::vector<int64_t> aux_starts(const HybridSimulationProblem &problem, int64_t M) {
    std::vector<int64_t> starts = problem.start_locations;
    if (starts.empty()) {
        starts.assign(std::size_t(M), problem.start_location);
    }
    return starts;
}

/// Raises if the inputs of HybridAutomaton::simulate are wrong.
void aux_check_inputs(const Tensor &x0, int64_t n, const HybridSimulationProblem &problem,
                      int64_t L) {
    if (!(x0.defined() && (x0.ndim() == 1 || x0.ndim() == 2) && x0.shape().back() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: initial_state must be (n) or (M, n), n = " + std::to_string(n));
    }
    if (!(problem.time_step > 0 && problem.t_final > problem.t_start)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: need time_step > 0 and t_final > t_start"));
    }
    // one start location per run, each a location of the automaton
    const int64_t M = x0.ndim() == 1 ? 1 : x0.shape()[0];
    const std::vector<int64_t> starts = aux_starts(problem, M);
    if (!(int64_t(starts.size()) == M)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("simulate: one start location per run"));
    }
    for (const int64_t s : starts) {
        if (!(s >= 0 && s < L)) {
            CORA_FAIL(Error::wrong_value, "simulate: no location " + std::to_string(s));
        }
    }
    // the input needs one row per step
    const auto &u = problem.input;
    if (!(!u || u->ndim() == 1 || u->shape()[u->ndim() - 2] >= aux_steps(problem))) {
        CORA_FAIL(Error::dimension_mismatch, "simulate: the input needs one row per step (" +
                                                 std::to_string(aux_steps(problem)) + ")");
    }
}


// The steps ---------------------------------------------------------------------------------------

/// The states of the runs and the locations at every time point of the runs, step by step.
struct Runs {
    std::vector<Tensor> states;
    std::vector<double> locations;
};

/// The runs one after the other, each step by step: a run that ends stays NaN, its location -1.
Runs aux_runs(const HybridAutomaton &HA, const Tensor &X0, const std::vector<int64_t> &starts,
              const HybridSimulationProblem &problem, int64_t K) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int64_t M = X0.shape()[0], n = HA.dim();
    Runs out;
    for (int64_t r = 0; r < M; ++r) {
        Tensor x = X0.slice(0, r, r + 1).squeeze(0);
        int64_t loc = starts[std::size_t(r)];
        bool alive = true;
        std::vector<Tensor> points{x};
        out.locations.push_back(double(loc));
        // a step of the size h, the last one up to the final time
        for (int64_t k = 0; k < K; ++k) {
            const double h = std::min(problem.time_step, problem.t_final - problem.t_start -
                                                             double(k) * problem.time_step);
            alive = alive && aux_step(HA, x, loc, aux_input(problem.input, r, k), h);
            points.push_back(alive ? x : x.full_like(Shape{n}, nan));
            out.locations.push_back(alive ? double(loc) : -1.0);
        }
        out.states.push_back(Tensor::stack(points, 0));
    }
    return out;
}

/// The inputs of every step of the M runs: one signal for all, one per run, or a table.
std::optional<Tensor> aux_inputs(const std::optional<Tensor> &u, int64_t M, int64_t K) {
    if (!u) {
        return std::nullopt;
    }
    const int64_t m = u->shape().back();
    return u->ndim() == 1   ? u->reshape(Shape{1, 1, m}).broadcast_to(Shape{M, K, m})
           : u->ndim() == 2 ? u->slice(0, 0, K).expand_dims(0).broadcast_to(Shape{M, K, m})
                            : u->slice(1, 0, K);
}

/// The time points of the runs: the steps, the last one at the final time.
std::vector<double> aux_times(const HybridSimulationProblem &problem, int64_t K) {
    std::vector<double> t;
    for (int64_t k = 0; k <= K; ++k) {
        t.push_back(std::min(problem.t_final, problem.t_start + double(k) * problem.time_step));
    }
    return t;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory HybridAutomaton::simulate(const HybridSimulationProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem.initial_state, dim(), problem, int64_t(locations_.size()));
    }

    // 1. the start states, one row per run
    const Tensor X0 = problem.initial_state.ndim() == 1 ? problem.initial_state.expand_dims(0)
                                                        : problem.initial_state;
    // 2. the number of runs
    const int64_t M = X0.shape()[0];
    // 3. the start location of each run
    const std::vector<int64_t> starts = aux_starts(problem, M);
    // 4. the number of steps
    const int64_t K = aux_steps(problem);
    // 5. the runs one after the other, each step by step
    const Runs runs = aux_runs(*this, X0, starts, problem, K);
    // 6. the runs as a trajectory: states (M, 1, K + 1, n), inputs, and the location of each point
    return Trajectory(aux_inputs(problem.input, M, K), Tensor::stack(runs.states, 0).expand_dims(1),
                      std::nullopt, aux_times(problem, K))
        .with_locations(Tensor::like(X0, runs.locations, {M, K + 1}));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
