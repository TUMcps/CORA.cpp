// cell_intervals - the boxes of cells of a partition
//
// The box of a cell runs from one divider to the next in every dimension. Numbers that are no
// cell are left out with a warning.
//
// Syntax:
//           boxes = C.cell_intervals();
//           boxes = C.cell_intervals(cells);
//
// Inputs:
//           C - a partition of dimension n
//           cells - cell numbers; optional, default: all
//
// Outputs:
//           boxes - one interval of dimension n per cell kept, in the order given
//
// See also: Partition::cell_zonotopes, Partition::cell_polytopes

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/cellIntervals.m
// CORALean: DiscrDynamics/GridPartition/Operations/CellIntervalsFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The numbers of `cells` that are cells, all cells if none are given.
std::vector<int64_t> aux_cells(const std::optional<std::vector<int64_t>> &cells, int64_t count) {
    std::vector<int64_t> kept;
    if (!cells) {
        kept.resize(std::size_t(count));
        std::iota(kept.begin(), kept.end(), int64_t{0});
        return kept;
    }
    for (const int64_t c : *cells) {
        if (c >= 0 && c < count) {
            kept.push_back(c);
        }
    }
    if (kept.size() != cells->size()) {
        warn(Warning::ignored_input, "some cells are out of bounds and are left out");
    }
    return kept;
}

/// The box of each row of segments.
std::vector<Interval> aux_boxes(const std::vector<std::vector<int64_t>> &rows,
                                const std::vector<std::vector<double>> &dividers,
                                const Tensor &like) {
    const auto n = static_cast<int64_t>(dividers.size());
    std::vector<Interval> boxes;
    for (const std::vector<int64_t> &row : rows) {
        std::vector<double> lo, hi;
        for (std::size_t j = 0; j < row.size(); ++j) {
            lo.push_back(dividers[j][std::size_t(row[j])]);
            hi.push_back(dividers[j][std::size_t(row[j]) + 1]);
        }
        boxes.emplace_back(Tensor::like(like, lo, {n}), Tensor::like(like, hi, {n}));
    }
    return boxes;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Interval>
Partition::cell_intervals(const std::optional<std::vector<int64_t>> &cells) const {
    // check inputs
    InputChecks checks;

    // 1. the cells asked for that exist
    const std::vector<int64_t> kept = aux_cells(cells, nr_of_cells());
    // 2. the box of each
    return aux_boxes(cell_segments(kept), dividers_, like_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
