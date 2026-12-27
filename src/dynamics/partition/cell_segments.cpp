// cell_segments - the segments of cells of a partition
//
// Mixed radix with the first dimension fastest, numbers from 0 (docs/cora-differences.md).
//
// Syntax:
//           segments = C.cell_segments(cells);
//
// Inputs:
//           C - a partition of dimension n
//           cells - cell numbers in [0, nr_of_cells())
//
// Outputs:
//           segments - one row (n) per cell
//
// See also: Partition::cell_indices

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/cellSegments.m
// CORALean: DiscrDynamics/GridPartition/Operations/CellSegmentsFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The digits of each number in the mixed radix of the segments, the first fastest.
std::vector<std::vector<int64_t>> aux_rows(const std::vector<int64_t> &cells,
                                           const std::vector<int64_t> &segments) {
    std::vector<std::vector<int64_t>> rows;
    for (int64_t cell : cells) {
        std::vector<int64_t> row;
        for (const int64_t s : segments) {
            row.push_back(cell % s);
            cell /= s;
        }
        rows.push_back(std::move(row));
    }
    return rows;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a number is no cell.
void aux_check_inputs(const std::vector<int64_t> &cells, int64_t count) {
    for (const int64_t c : cells) {
        if (!(c >= 0 && c < count)) {
            CORA_FAIL(Error::wrong_value, "the cell " + std::to_string(c) + " is not in [0, " +
                                              std::to_string(count) + ")");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<int64_t>>
Partition::cell_segments(const std::vector<int64_t> &cells) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(cells, nr_of_cells());
    }

    // 1. each number in the mixed radix of the segments
    return aux_rows(cells, nr_of_segments());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
