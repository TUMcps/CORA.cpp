// vehicle_body_distribution - spreads the probabilities of the centers over the body of a vehicle
//
//           q = sum_i probabilities(i) share(new, cell(i) + [-stretch / 2, stretch / 2])
//
// The share of an interval in a cell is that of its length; what leaves the new cells is lost.
//
// Syntax:
//           Tensor q = vehicle_body_distribution(old_cells, new_cells, stretch, probabilities);
//
// Inputs:
//           old_cells - the cells of the centers, a partition of dimension 1 with N cells
//           new_cells - the cells of the result, of dimension 1
//           stretch - the length of the body, not negative
//           probabilities - the probability of every old cell (N)
//
// Outputs:
//           q - the probability of every new cell (M)
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/vehicleBodyDistribution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Adds the probability p of the cell [low, high], widened by the body, to the new cells.
void aux_spread(const Partition &new_cells, double low, double high, double p, const Tensor &like,
                std::vector<double> &q) {
    const CellShares shares = new_cells.exact_intersecting_cells(
        sets::Interval(Tensor::like(like, {low}, {1}), Tensor::like(like, {high}, {1})));
    for (std::size_t j = 0; j < q.size(); ++j) {
        q[j] += p * shares.shares[j + 1];
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless both partitions have dimension 1 and p has one entry per old cell.
void aux_check_inputs(const Partition &old_cells, const Partition &new_cells, double stretch,
                      const Tensor &p) {
    if (!(old_cells.dim() == 1 && new_cells.dim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the partitions must have dimension 1");
    }
    if (!(p.ndim() == 1 && p.size(0) == old_cells.nr_of_cells())) {
        CORA_FAIL(Error::dimension_mismatch, "one probability per old cell");
    }
    if (!(stretch >= 0.0 && std::isfinite(stretch))) {
        CORA_FAIL(Error::wrong_value, "stretch must be finite and not negative");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor vehicle_body_distribution(const Partition &old_cells, const Partition &new_cells,
                                 double stretch, const Tensor &probabilities) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(old_cells, new_cells, stretch, probabilities);
    }

    // 1. nothing in any new cell
    const std::vector<double> p = probabilities.data();
    std::vector<double> q(std::size_t(new_cells.nr_of_cells()), 0.0);
    // 2. every old cell with a probability, widened by the body
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p[i] != 0.0) {
            aux_spread(new_cells, old_cells.dividers()[0][i] - 0.5 * stretch,
                       old_cells.dividers()[0][i + 1] + 0.5 * stretch, p[i], probabilities, q);
        }
    }
    // 3. as a tensor
    return Tensor::like(probabilities, q, {new_cells.nr_of_cells()});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
