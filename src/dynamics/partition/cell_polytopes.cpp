// cell_polytopes - the boxes of cells of a partition as polytopes
//
// The Polytope of each box of cell_intervals.
//
// Syntax:
//           sets = C.cell_polytopes();
//           sets = C.cell_polytopes(cells);
//
// Inputs:
//           C - a partition of dimension n
//           cells - cell numbers; optional, default: all
//
// Outputs:
//           sets - one polytope of dimension n per cell kept
//
// See also: Partition::cell_intervals

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/cellPolytopes.m
// CORALean: DiscrDynamics/GridPartition/Operations/CellPolytopesFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::vector<Polytope>
Partition::cell_polytopes(const std::optional<std::vector<int64_t>> &cells) const {
    // check inputs
    InputChecks checks;

    // 1. the polytope of every box
    const std::vector<Interval> boxes = cell_intervals(cells);
    return {boxes.begin(), boxes.end()};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
