// priv - the private functions of markov_chain: how the inputs change
//
// Syntax:
//           Tensor G = priv_input_change(m, gamma);
//
// Inputs:
//           m - the number of inputs
//           gamma - how freely the inputs change, positive
//
// Outputs:
//           G - column j: the probability of the inputs that follow the input j (m, m)
//
// See also: cora/dynamics/markov_chain/markov_chain.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// The weights 1 / ((i - j)^2 + gamma), every column of the sum 1.
Tensor priv_input_change(int64_t m, double gamma);

/// Raises unless the segments of the first dimension have one width and `cell` is in the first.
void priv_check_road(const Partition &field, int64_t cell);


/// The matrices of the inputs of a chain and the change of the inputs.
struct DriveMaps {
    std::vector<SparseMatrix> T, OT;
    std::vector<std::vector<char>> known; ///< per input, whether a state has transitions
    Tensor change;
};

/// The probabilities (N + 1, m) over a step and at its end.
struct DriveStep {
    Tensor over, end;
};

/// The maps of the chain for the weight gamma.
DriveMaps priv_drive_maps(const MarkovChain &chain, double gamma);

/// One step of the pairs p (N + 1, m): the states move, then the inputs change as the free driver
/// `free` (m) does, no more than the limits (N + 1, m), if given.
DriveStep priv_drive_step(const DriveMaps &maps, const Tensor &p, const Tensor &free,
                          const std::optional<Tensor> &limits);

/// The free inputs of a problem (m), uniform by default, like p.
Tensor priv_free_inputs(const MarkovProblem &problem, const Tensor &p);

/// The limits of the step k of a problem (N + 1, m), none if the problem has none.
std::optional<Tensor> priv_limits(const MarkovProblem &problem, int64_t k);

/// The pairs (N + 1, m) with the probabilities `mass` (N + 1) at the input `input` of m.
Tensor priv_at_input(const Tensor &mass, int64_t input, int64_t m);

/// Raises unless the problem fits the chain.
void priv_check_problem(const MarkovProblem &problem, const MarkovChain &chain);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
