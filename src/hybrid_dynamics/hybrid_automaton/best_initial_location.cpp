// best_initial_location - the location to simulate a run from
//
// Several invariants may hold the first state of a measured run. Of the locations whose invariant
// holds it, the one whose flow (without jumps) follows the run best: the mean squared distance of
// the flow from the first state to the run, up to the time the flow leaves the invariant. The first
// location of the least cost wins; with no invariant holding the first state, it is location 0.
//
// Error::dimension_mismatch is raised if x is no matrix (K, n) with K >= 1; Error::wrong_value if
// time_step is not positive (with input checks on).
//
// Syntax:
//           l = HA.best_initial_location(x, time_step);
//           l = HA.best_initial_location(x, time_step, u);
//
// Inputs:
//           HA - a hybrid automaton with n states
//           x - the states of the run at the multiples of time_step (K, n)
//           time_step - the sampling time, positive
//           u - the inputs: one per step (K - 1, m) or (K, m), or one for all steps (m); default:
//             none
//
// Outputs:
//           l - the location, numbered from 0
//
// See also: simulate, identify

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/bestInitialMode.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "hybrid_dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The mean squared distance of the flow of the location from the first state to the trajectory x,
/// as long as it stays in the invariant; infinite if the first state is not in the invariant.
double aux_flow_cost(const Location &L, const Tensor &x, const std::optional<Tensor> &u,
                     double time_step) {
    const int64_t K = x.shape()[0];
    const Tensor x0 = x.slice(0, 0, 1).squeeze(0);
    if (!priv_region_contains(L.invariant(), x0, numerics::kRegionSlack, "best_initial_location")) {
        return std::numeric_limits<double>::infinity();
    }
    // the flow from the first state, as long as it stays in the invariant
    Tensor z = x0;
    double cost = 0;
    int64_t count = 1;
    for (int64_t k = 1; k < K; ++k) {
        std::optional<Tensor> uk;
        if (u) {
            uk = u->ndim() == 1 ? *u : u->slice(0, k - 1, k).squeeze(0);
        }
        z = priv_flow_step(L, z, uk, time_step);
        if (!priv_region_contains(L.invariant(), z, numerics::kRegionSlack,
                                  "best_initial_location")) {
            break;
        }
        cost += (z - x.slice(0, k, k + 1).squeeze(0)).square().sum().item();
        ++count;
    }
    // the mean squared distance
    return cost / double(count);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of HybridAutomaton::best_initial_location are wrong.
void aux_check_inputs(const HybridAutomaton &self, const Tensor &x, double time_step) {
    if (!(x.ndim() == 2 && x.shape()[1] == self.dim() && x.shape()[0] >= 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("best_initial_location: x must be (K, n)"));
    }
    if (!(time_step > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("best_initial_location: time_step must be > 0"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t HybridAutomaton::best_initial_location(const Tensor &x, double time_step,
                                               const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x, time_step);
    }

    // 1. the least cost so far
    double best = std::numeric_limits<double>::infinity();
    // 2. the location of the least cost
    int64_t choice = 0;
    // 3. the cost of the flow of each location, the least wins
    for (int64_t l = 0; l < int64_t(locations_.size()); ++l) {
        const double cost = aux_flow_cost(locations_[std::size_t(l)], x, u, time_step);
        if (cost < best) {
            best = cost;
            choice = l;
        }
    }
    // 4. the best location
    return choice;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
