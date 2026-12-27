// nr_of_cells - the number of cells of a partition
//
// The product of the numbers of segments of all dimensions.
//
// Syntax:
//           n = C.nr_of_cells();
//
// Inputs:
//           C - a partition
//
// Outputs:
//           n - the number of cells
//
// See also: Partition::nr_of_segments

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/nrOfCells.m
// CORALean: DiscrDynamics/GridPartition/Operations/NrOfCellsFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

int64_t Partition::nr_of_cells() const {
    // check inputs
    InputChecks checks;

    // 1. the product of the segments
    const std::vector<int64_t> count = nr_of_segments();
    return std::accumulate(count.begin(), count.end(), int64_t{1}, std::multiplies<>());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
