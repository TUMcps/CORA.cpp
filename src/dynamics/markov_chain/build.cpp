// build - the transitions of a Markov chain from a cell, by runs
//
// The probability of a state is the share of the points in it. A point on the border of several
// cells counts for the first of them, a point outside of all cells for the outside.
//
// Syntax:
//           chain.build(ends, during, input, cell);
//
// Inputs:
//           chain - a Markov chain over a partition of dimension n
//           ends - the ends of runs from the cell with the input (K, n)
//           during - the states of the runs at times spread evenly over the step (L, n)
//           input - the number of the input, from 0; new inputs are added
//           cell - the number of the cell, from 0
//
// Outputs:
//           chain - the chain with the transitions, in place
//
// See also: build_reach, Partition::intersecting_cells
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build.m
// CORALean: DiscrDynamics/MarkovChain/Operations/Build.lean
// CORA: discrDynamics/@markovchain/private/priv_transitionProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The share of the points in every state that has one.
std::vector<std::pair<int64_t, double>> aux_shares(const Partition &field, const Tensor &points) {
    std::map<int64_t, int64_t> counts;
    for (int64_t k = 0; k < points.size(0); ++k) {
        // the first cell of the point, -1 for the outside
        ++counts[field.intersecting_cells(points.slice(0, k, k + 1).squeeze(0)).cells.front() + 1];
    }
    std::vector<std::pair<int64_t, double>> shares;
    shares.reserve(counts.size());
    for (const auto &[state, count] : counts) {
        shares.emplace_back(state, double(count) / double(points.size(0)));
    }
    return shares;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of MarkovChain::build are wrong.
void aux_check_inputs(const Tensor &ends, const Tensor &during, int64_t input, int64_t cell,
                      const Partition &field) {
    for (const Tensor *points : {&ends, &during}) {
        if (!(points->ndim() == 2 && points->size(0) >= 1 && points->size(1) == field.dim())) {
            CORA_FAIL(Error::dimension_mismatch, "the points must be rows of dimension " +
                                                     std::to_string(field.dim()) +
                                                     ", at least one");
        }
    }
    if (input < 0 || cell < 0 || cell >= field.nr_of_cells()) {
        CORA_FAIL(Error::out_of_domain, "the cell must be one of the " +
                                            std::to_string(field.nr_of_cells()) +
                                            " cells, the input not negative");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void MarkovChain::build(const Tensor &ends, const Tensor &during, int64_t input, int64_t cell) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(ends, during, input, cell, field_);
    }

    // 1. the columns of the state of the cell
    Transitions &columns = transitions(input);
    // 2. the shares at the end and over the step
    columns.T[std::size_t(cell) + 1] = aux_shares(field_, ends);
    columns.OT[std::size_t(cell) + 1] = aux_shares(field_, during);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
