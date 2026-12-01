// simulate - runs of a hybrid automaton, as CORA's hybridAutomaton.simulate
//
// Every run flows in its location (priv_flow_step: exact for a linear flow) and is recorded at the
// multiples of time_step. When a step leaves the invariant, bisection finds the time the run
// leaves it; the first transition whose guard holds that point fires: the reset maps it, the run
// continues in the target for the rest of the step. A run that leaves its invariant where no guard
// holds it stops (CORA ends the simulation there too); its later points are NaN. The input is
// constant (m), or one per step (K, m) or (M, K, m).
//
// Syntax:
//           HybridSimulation s = HA.simulate({.initial_state = x0, .t_final = 3});
//
// Inputs:
//           problem - initial_state (n) or (M, n), start location(s), times, input and time_step
//
// Outputs:
//           s - the runs as a Trajectory (u, x (M, 1, K + 1, n)) and the location of every point
//
// See also: reach, identify

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "hybrid_dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <cmath>
#include <limits>
#include <vector>

namespace cora {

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
                                     "simulate"))
                lo = mid;
            else
                hi = mid;
        }
        const Tensor at = priv_flow_step(L, x, u, hi);
        // the first transition whose guard holds the point fires
        const Transition *fired = nullptr;
        for (const Transition &T : L.transitions())
            if (priv_region_contains(T.guard(), at, kGuardTol, "simulate")) {
                fired = &T;
                break;
            }
        if (!fired) return false;
        const std::optional<Tensor> uj = fired->reset().input_dim() > 0 ? u : std::nullopt;
        x = fired->reset().evaluate(at, uj);
        loc = fired->target();
        left -= hi;
        if (left <= 0) return true;
    }
    return false;
}

// The Inputs --------------------------------------------------------------------------------------

/// The input of run r at step k: none, one for all, one per step, or one per run and step.
std::optional<Tensor> aux_input(const std::optional<Tensor> &u, int64_t r, int64_t k) {
    if (!u) return std::nullopt;
    if (u->ndim() == 1) return u;
    if (u->ndim() == 2) return u->slice(0, k, k + 1).squeeze(0);
    return u->slice(0, r, r + 1).slice(1, k, k + 1).reshape(Shape{u->shape()[2]});
}

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of HybridAutomaton::simulate are wrong.
void aux_check_inputs(const Tensor &x0, int64_t n, const HybridSimulationProblem &problem) {
    if (!(x0.defined() && (x0.ndim() == 1 || x0.ndim() == 2) && x0.shape().back() == n))
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: initial_state must be (n) or (M, n), n = " + std::to_string(n));
    if (!(problem.time_step > 0 && problem.t_final > problem.t_start))
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate: need time_step > 0 and t_final > t_start"));
}

/// Raises if the inputs of HybridAutomaton::simulate are wrong.
void aux_check_late(const std::vector<int64_t> &starts, int64_t M, int64_t L) {
    if (!(int64_t(starts.size()) == M))
        CORA_FAIL(Error::dimension_mismatch, std::string("simulate: one start location per run"));
    for (const int64_t s : starts)
        if (!(s >= 0 && s < L))
            CORA_FAIL(Error::wrong_value, "simulate: no location " + std::to_string(s));
}

/// Raises if the inputs of HybridAutomaton::simulate are wrong.
void aux_check_late(const std::optional<Tensor> &u, int64_t K) {
    if (!(!u || u->ndim() == 1 || u->shape()[u->ndim() - 2] >= K))
        CORA_FAIL(Error::dimension_mismatch,
                  "simulate: the input needs one row per step (" + std::to_string(K) + ")");
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridSimulation HybridAutomaton::simulate(const HybridSimulationProblem &problem) const {
    // check inputs
    InputChecks checks;

    const Tensor &x0 = problem.initial_state;
    const int64_t n = dim(), L = int64_t(locations_.size());

    if (checks.on()) aux_check_inputs(x0, n, problem);

    // the runs and their start locations
    const Tensor X0 = x0.ndim() == 1 ? x0.expand_dims(0) : x0;
    const int64_t M = X0.shape()[0];
    std::vector<int64_t> starts = problem.start_locations;
    if (starts.empty()) starts.assign(std::size_t(M), problem.start_location);

    if (checks.on()) aux_check_late(starts, M, L);

    const int64_t K = int64_t(
        std::ceil((problem.t_final - problem.t_start) / problem.time_step - numerics::kStepCount));
    const std::optional<Tensor> &u = problem.input;

    if (checks.on()) aux_check_late(u, K);

    // the runs one after the other, each step by step
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<Tensor> runs;
    std::vector<double> locations;
    for (int64_t r = 0; r < M; ++r) {
        Tensor x = X0.slice(0, r, r + 1).squeeze(0);
        int64_t loc = starts[std::size_t(r)];
        bool alive = true;
        std::vector<Tensor> points{x};
        locations.push_back(double(loc));
        for (int64_t k = 0; k < K; ++k) {
            const double h = std::min(problem.time_step, problem.t_final - problem.t_start -
                                                             double(k) * problem.time_step);
            alive = alive && aux_step(*this, x, loc, aux_input(u, r, k), h);
            points.push_back(alive ? x : x.full_like(Shape{n}, nan));
            locations.push_back(alive ? double(loc) : -1.0);
        }
        runs.push_back(Tensor::stack(points, 0));
    }
    // the runs as a trajectory: the states (M, 1, K + 1, n) and the inputs of every step
    std::optional<Tensor> U;
    if (u) {
        const int64_t m = u->shape().back();
        U = u->ndim() == 1   ? u->reshape(Shape{1, 1, m}).broadcast_to(Shape{M, K, m})
            : u->ndim() == 2 ? u->slice(0, 0, K).expand_dims(0).broadcast_to(Shape{M, K, m})
                             : u->slice(1, 0, K);
    }
    std::vector<double> t;
    for (int64_t k = 0; k <= K; ++k)
        t.push_back(std::min(problem.t_final, problem.t_start + double(k) * problem.time_step));
    HybridSimulation out{Trajectory(U, Tensor::stack(runs, 0).expand_dims(1), std::nullopt, t),
                         Tensor::like(X0, locations, {M, K + 1})};
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
