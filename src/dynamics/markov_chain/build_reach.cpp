// build_reach - the transitions of a Markov chain from a cell, by reachable sets
//
// The probability of a state at the end of the step is the share of its cell in the volume of the
// last set at a time point; over the step it is the mean of these shares over the sets of the time
// intervals. For the branches of a hybrid automaton the shares of all are added with their weights,
// by default the share of their last set in the volume of all last sets.
//
// Syntax:
//           chain.build_reach({R}, input, cell);
//           chain.build_reach(branches, input, cell, weights);
//
// Inputs:
//           chain - a Markov chain over a partition of dimension n
//           R - the reachable sets from the cell with the inputs, one result per branch
//           input - the number of the input, from 0; new inputs are added
//           cell - the number of the cell, from 0
//           weights - the share of every branch, of the sum 1; optional, default: by the volume
//
// Outputs:
//           chain - the chain with the transitions, in place
//
// See also: build, Partition::exact_intersecting_cells
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build_reach.m
// CORALean: DiscrDynamics/MarkovChain/Operations/BuildReach.lean
// CORA: discrDynamics/@markovchain/private/priv_transitionProbability_reach.m
// CORA: discrDynamics/@markovchain/private/priv_transitionFraction.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The volume of a set, which must be positive.
double aux_volume(const Zonotope &S) {
    const double volume = Polytope(S).volume();
    if (!(volume > 0 && std::isfinite(volume))) {
        CORA_FAIL(Error::not_supported,
                  std::string("a reachable set without volume has no shares of the cells; build "
                              "takes points"));
    }
    return volume;
}

/// The share of the last set of every branch in the volume of all.
std::vector<double> aux_fractions(const std::vector<ReachSet<>> &R) {
    std::vector<double> volumes;
    volumes.reserve(R.size());
    for (const ReachSet<> &branch : R) {
        volumes.push_back(aux_volume(branch.time_point.back()));
    }
    const double total = std::accumulate(volumes.begin(), volumes.end(), 0.0);
    for (double &v : volumes) {
        v /= total;
    }
    return volumes;
}

/// Adds the shares of S in the states, times the weight.
void aux_add(const Partition &field, const Zonotope &S, double weight, std::vector<double> &sum) {
    aux_volume(S);
    const std::vector<double> shares = field.exact_intersecting_cells(S).shares;
    for (std::size_t i = 0; i < sum.size(); ++i) {
        sum[i] += weight * shares[i];
    }
}

/// The entries that are not 0, with their states; rounding below 0 is cut.
std::vector<std::pair<int64_t, double>> aux_nonzeros(const std::vector<double> &p) {
    std::vector<std::pair<int64_t, double>> entries;
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p[i] > numerics::kNoProbability) {
            entries.emplace_back(int64_t(i), p[i]);
        }
    }
    return entries;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the weights are the shares of the branches.
void aux_check_weights(const std::vector<double> &weights, std::size_t branches) {
    bool valid = weights.size() == branches;
    for (const double w : weights) {
        valid = valid && w >= 0;
    }
    if (!valid || std::abs(std::accumulate(weights.begin(), weights.end(), 0.0) - 1) >
                      numerics::kProbabilitySum) {
        CORA_FAIL(Error::wrong_value,
                  std::string("weights must be the shares of the branches, of the sum 1"));
    }
}

/// Raises if the inputs of MarkovChain::build_reach are wrong.
void aux_check_inputs(const std::vector<ReachSet<>> &R, int64_t input, int64_t cell,
                      const std::optional<std::vector<double>> &weights, const Partition &field) {
    bool valid = !R.empty();
    for (const ReachSet<> &branch : R) {
        valid = valid && !branch.time_point.empty() && !branch.time_interval.empty() &&
                branch.time_point.back().dim() == field.dim();
    }
    if (!valid) {
        CORA_FAIL(Error::dimension_mismatch, "needs reachable sets of dimension " +
                                                 std::to_string(field.dim()) +
                                                 " over the step and at its end");
    }
    if (input < 0 || cell < 0 || cell >= field.nr_of_cells()) {
        CORA_FAIL(Error::out_of_domain, "the cell must be one of the " +
                                            std::to_string(field.nr_of_cells()) +
                                            " cells, the input not negative");
    }
    if (weights) {
        aux_check_weights(*weights, R.size());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void MarkovChain::build_reach(const std::vector<ReachSet<>> &R, int64_t input, int64_t cell,
                              const std::optional<std::vector<double>> &weights) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R, input, cell, weights, field_);
    }

    // 1. the shares of the branches
    const std::vector<double> share = weights ? *weights : aux_fractions(R);
    // 2. those of the states at the end and over the step, added over the branches
    std::vector<double> end;
    end.resize(std::size_t(nr_of_states()));
    std::vector<double> over = end;
    // 3. one branch after the other
    for (std::size_t k = 0; k < R.size(); ++k) {
        aux_add(field_, R[k].time_point.back(), share[k], end);
        for (const Zonotope &S : R[k].time_interval) {
            aux_add(field_, S, share[k] / double(R[k].time_interval.size()), over);
        }
    }
    // 4. the columns of the state of the cell
    Transitions &columns = transitions(input);
    columns.T[std::size_t(cell) + 1] = aux_nonzeros(end);
    columns.OT[std::size_t(cell) + 1] = aux_nonzeros(over);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
