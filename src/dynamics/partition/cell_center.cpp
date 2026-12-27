// cell_center - the centers of cells of a partition
//
// (lower + upper) / 2 of the box of each cell. The cells are always given
// (docs/cora-differences.md).
//
// Syntax:
//           c = C.cell_center(cells);
//
// Inputs:
//           C - a partition of dimension n
//           cells - cell numbers
//
// Outputs:
//           c - one point (n) per cell; none if a number is no cell
//
// See also: Partition::cell_intervals

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/cellCenter.m
// CORALean: DiscrDynamics/GridPartition/Operations/CellCenterFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cstdint>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The midpoint of the box of every cell; none if a number is no cell.
std::vector<Tensor> aux_centers(const Partition &C, const std::vector<int64_t> &cells) {
    const int64_t count = C.nr_of_cells();
    if (!std::all_of(cells.begin(), cells.end(),
                     [count](int64_t c) { return c >= 0 && c < count; })) {
        warn(Warning::ignored_input, "some cells are out of bounds: no center is returned");
        return {};
    }
    std::vector<Tensor> centers;
    for (const Interval &box : C.cell_intervals(cells)) {
        centers.push_back((box.inf() + box.sup()) * 0.5);
    }
    return centers;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> Partition::cell_center(const std::vector<int64_t> &cells) const {
    // check inputs
    InputChecks checks;

    // 1. the midpoint of every box; none for a number that is no cell
    return aux_centers(*this, cells);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
