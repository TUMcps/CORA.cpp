// interaction - how the inputs of a following vehicle depend on a leading one
//
// For every cell of the follower behind the leader, and every input of the leader, the inputs of
// the follower are tried from the smallest until one leads to a crash, for the horizons t, 4 t
// and 8 t: the safe ones weigh 1, the others 1e-4, averaged over the three. Elsewhere only the
// first weighs 1. From outside the state space the follower takes the first input.
//
// Syntax:
//           Tensor theta = interaction(states, inputs, horizon);
//
// Inputs:
//           states - the cells of position and velocity, a partition of dimension 2 of N cells
//           inputs - the cells of the accelerations, a partition of dimension 1 of U cells
//           horizon - the time step t
//
// Outputs:
//           theta - ((N + 1) U, (N + 1) U): follower (state, input) by leader (state, input)
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/interaction/interaction.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The length of a car and the weight of an input that is not safe.
constexpr double kCarLength = 5.0, kUnsafe = 1e-4; // NOLINT(tolerance): a weight of the matrix

/// The centers of all cells, one row of values each.
std::vector<std::vector<double>> aux_centers(const Partition &C) {
    std::vector<int64_t> cells(std::size_t(C.nr_of_cells()));
    std::iota(cells.begin(), cells.end(), int64_t{0});
    std::vector<std::vector<double>> centers;
    for (const Tensor &c : C.cell_center(cells)) {
        centers.push_back(c.data());
    }
    return centers;
}

/// The averaged weights of the follower's inputs behind a leader with the input u.
CORA_FROM_NUMBERS std::vector<double> aux_weights(const std::vector<double> &follower,
                                                  const std::vector<double> &leader,
                                                  const std::vector<std::vector<double>> &inputs,
                                                  double u, double horizon) {
    const std::size_t count = inputs.size();
    std::vector<double> weights(count, 0.0);
    const Tensor f = Tensor::from_data(follower, {2});
    const Tensor l = Tensor::from_data(leader, {2});
    for (const double factor : {1.0, 4.0, 8.0}) {
        std::size_t safe = 0;
        while (safe < count && !crash_check(f, l, inputs[safe][0], u, factor * horizon)) {
            ++safe;
        }
        safe = safe == 0 ? 1 : safe;
        for (std::size_t i = 0; i < count; ++i) {
            weights[i] += (i < safe ? 1.0 : kUnsafe) / 3.0;
        }
    }
    return weights;
}

/// The blocks (U, U, N + 1, N + 1) of every pair of inputs, the follower first.
std::vector<double> aux_blocks(const Partition &states, const Partition &inputs, double horizon) {
    const std::vector<std::vector<double>> x = aux_centers(states);
    const std::vector<std::vector<double>> u = aux_centers(inputs);
    const std::size_t n = x.size() + 1, m = u.size();
    std::vector<double> blocks(m * m * n * n, 0.0);
    const std::vector<double> alone = [&] {
        std::vector<double> w(m, kUnsafe);
        w[0] = 1.0;
        return w;
    }();
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::vector<double> follower{x[i][0] + kCarLength, x[i][1]};
        for (std::size_t j = 0; j < x.size(); ++j) {
            for (std::size_t b = 0; b < m; ++b) {
                const std::vector<double> w = follower[0] < x[j][0]
                                                  ? aux_weights(follower, x[j], u, u[b][0], horizon)
                                                  : alone;
                for (std::size_t a = 0; a < m; ++a) {
                    blocks[((a * m + b) * n + i + 1) * n + j + 1] = w[a];
                }
            }
        }
    }
    // a follower outside takes the first input, whatever the leader does
    for (std::size_t b = 0; b < m; ++b) {
        for (std::size_t j = 0; j < n; ++j) {
            blocks[b * n * n + j] = 1.0;
        }
    }
    return blocks;
}


/// The blocks as a tensor.
CORA_FROM_NUMBERS Tensor aux_tensor(const Partition &states, const Partition &inputs,
                                    double horizon) {
    const int64_t n = states.nr_of_cells() + 1, m = inputs.nr_of_cells();
    return Tensor::from_data(aux_blocks(states, inputs, horizon), {m, m, n, n});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the states have dimension 2, the inputs 1 and the horizon is positive.
void aux_check_inputs(const Partition &states, const Partition &inputs, double horizon) {
    if (!(states.dim() == 2 && inputs.dim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the states must have dimension 2 and the inputs dimension 1");
    }
    if (!(horizon > 0.0 && std::isfinite(horizon))) {
        CORA_FAIL(Error::wrong_value, "the horizon must be positive and finite");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor interaction(const Partition &states, const Partition &inputs, double horizon) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(states, inputs, horizon);
    }

    // 1. the blocks of every pair of inputs
    const Tensor blocks = aux_tensor(states, inputs, horizon);
    // 2. as one matrix
    return convert_interaction_matrix(blocks);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
