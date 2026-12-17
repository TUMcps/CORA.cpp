// priv_simulate_runs - the runs of simulate of a hybrid automaton
//
// Each run flows step by step (priv_flow_step); where the end of a step leaves the invariant, the
// time it leaves is found by bisection, the first transition whose guard holds that point fires,
// its reset maps the state and the run goes on in the target for the rest of the step. A run that
// leaves the invariant through no guard, or jumps too often in one step (a Zeno run), stops: its
// later points are NaN and their location -1.
//
// priv_random_problem draws the start states and one constant input per run, uniform points of
// the sets (no vertices).
//
// Syntax:
//           traj = priv_simulate_runs(at, X0, starts, problem);
//           problem = priv_random_problem(X0, U, num_samples, rng, t_start, t_final, time_step);
//
// Inputs:
//           at - the location of an index
//           X0 - the start states (M, n)
//           starts - the start location of each run
//           problem - the problem of HybridAutomaton::simulate (checked)
//
// Outputs:
//           traj - the runs (M, 1, K + 1, n), their inputs and the location of every point
//
// See also: HybridAutomaton::simulate, ParallelHybridAutomaton::simulate

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: hybridDynamics/@location/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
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
bool aux_step(const LocationAt &location_at, Tensor &x, int64_t &loc,
              const std::optional<Tensor> &u, double h) {
    double left = h;
    for (int jumps = 0; jumps <= kJumpsPerStep; ++jumps) {
        const Location &L = location_at(loc);
        const Tensor end = priv_flow_step(L, x, u, left);
        if (priv_region_contains(L.invariant(), end, kRegionTol)) {
            x = end;
            return true;
        }
        // the time the run leaves the invariant, by bisection
        double lo = 0, hi = left;
        for (int i = 0; i < kBisections; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (priv_region_contains(L.invariant(), priv_flow_step(L, x, u, mid), kRegionTol)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const Tensor at = priv_flow_step(L, x, u, hi);
        // the first transition whose guard holds the point fires
        const Transition *fired = nullptr;
        for (const Transition &T : L.transitions()) {
            if (priv_region_contains(T.guard(), at, kGuardTol)) {
                fired = &T;
                break;
            }
        }
        if (!fired) {
            return false;
        }
        const std::optional<Tensor> uj = reset_input_dim(fired->reset()) > 0 ? u : std::nullopt;
        x = reset_evaluate(fired->reset(), at, uj);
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


// The steps ---------------------------------------------------------------------------------------

/// The states of the runs and the locations at every time point of the runs, step by step.
struct Runs {
    std::vector<Tensor> states;
    std::vector<double> locations;
};

/// The runs one after the other, each step by step: a run that ends stays NaN, its location -1.
Runs aux_runs(const LocationAt &at, const Tensor &X0, const std::vector<int64_t> &starts,
              const HybridSimulationProblem &problem, int64_t K) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int64_t M = X0.shape()[0], n = X0.shape()[1];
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
            alive = alive && aux_step(at, x, loc, aux_input(problem.input, r, k), h);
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

/// The number of steps of the simulation.
int64_t aux_steps(const HybridSimulationProblem &problem) {
    return int64_t(
        std::ceil((problem.t_final - problem.t_start) / problem.time_step - numerics::kStepCount));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory priv_simulate_runs(const LocationAt &at, const Tensor &X0,
                              const std::vector<int64_t> &starts,
                              const HybridSimulationProblem &problem) {
    // 1. the number of steps
    const int64_t M = X0.shape()[0];
    const int64_t K = aux_steps(problem);
    // 2. the runs one after the other, each step by step
    const Runs runs = aux_runs(at, X0, starts, problem, K);
    // 3. the runs as a trajectory: states (M, 1, K + 1, n), inputs, and the location of each point
    return Trajectory(aux_inputs(problem.input, M, K), Tensor::stack(runs.states, 0).expand_dims(1),
                      std::nullopt, aux_times(problem, K))
        .with_locations(Tensor::like(X0, runs.locations, {M, K + 1}));
}

HybridSimulationProblem priv_random_problem(const sets::ContSet &X0,
                                            const std::optional<sets::Zonotope> &U,
                                            int64_t num_samples, Rng &rng, double t_start,
                                            double t_final, double time_step) {
    // 1. the start states, one per run
    HybridSimulationProblem p{.initial_state = X0.rand_point(num_samples, rng),
                              .t_start = t_start,
                              .t_final = t_final,
                              .time_step = time_step};
    // 2. a constant random input per run, held over every step
    if (U) {
        const Tensor u = U->rand_point(num_samples, rng);
        const int64_t K = aux_steps(p), m = u.shape().back();
        p.input = u.expand_dims(1).broadcast_to(Shape{num_samples, K, m});
    }
    // 3. the problem of the random runs
    return p;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
