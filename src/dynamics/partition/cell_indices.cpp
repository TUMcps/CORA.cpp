// cell_indices - the numbers of the cells of rows of segments
//
// Mixed radix with the first dimension fastest; -1 for a row with a segment out of range.
//
// Syntax:
//           cells = C.cell_indices(segments);
//
// Inputs:
//           C - a partition of dimension n
//           segments - rows of n segment numbers from 0
//
// Outputs:
//           cells - one cell number per row, -1 out of range
//
// See also: Partition::cell_segments

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/cellIndices.m
// CORALean: DiscrDynamics/GridPartition/Operations/CellIndicesFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of the cell of the segments, -1 if one is out of range.
int64_t aux_number(const std::vector<int64_t> &row, const std::vector<int64_t> &count) {
    int64_t number = 0, factor = 1;
    for (std::size_t j = 0; j < count.size(); ++j) {
        if (row[j] < 0 || row[j] >= count[j]) {
            return -1;
        }
        number += row[j] * factor;
        factor *= count[j];
    }
    return number;
}

/// The number of the cell of every row.
std::vector<int64_t> aux_numbers(const std::vector<std::vector<int64_t>> &rows,
                                 const std::vector<int64_t> &count) {
    std::vector<int64_t> cells;
    cells.reserve(rows.size());
    for (const std::vector<int64_t> &row : rows) {
        cells.push_back(aux_number(row, count));
    }
    return cells;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a row has not one segment per dimension.
void aux_check_inputs(const std::vector<std::vector<int64_t>> &segments, int64_t n) {
    for (const std::vector<int64_t> &row : segments) {
        if (!(int64_t(row.size()) == n)) {
            CORA_FAIL(Error::dimension_mismatch, "every row needs " + std::to_string(n) +
                                                     " segments, got " +
                                                     std::to_string(row.size()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t>
Partition::cell_indices(const std::vector<std::vector<int64_t>> &segments) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(segments, dim());
    }

    // 1. one number per row
    return aux_numbers(segments, nr_of_segments());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
