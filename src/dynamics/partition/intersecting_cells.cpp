// intersecting_cells - the cells of a partition that a set may meet
//
// Every cell that the interval enclosure of the set meets within 1e-12 in each dimension, in
// increasing order; -1 is added if the enclosure leaves the state space. Outer: a cell that holds
// a point of the set is returned. The result holds the numbers and the segments of the cells.
//
// Syntax:
//           R = C.intersecting_cells(S);
//           R = C.intersecting_cells(x);
//
// Inputs:
//           C - a partition of dimension n
//           S - a nonempty set of dimension n, of any class with an interval; not a batch
//           x - a point (n)
//
// Outputs:
//           R - R.cells the cell numbers, R.segments their segments, R.error whether a dimension
//             has no cell that meets the set (then cells is {-1})
//
// Guarantee: outer
//
// See also: Partition::exact_intersecting_cells

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/intersectingCells.m
// CORALean: DiscrDynamics/GridPartition/Operations/IntersectingCells.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The segments of every dimension with upper >= lo - tol and lower <= hi + tol.
std::vector<std::vector<int64_t>> aux_meeting(const std::vector<std::vector<double>> &dividers,
                                              const std::vector<double> &lo,
                                              const std::vector<double> &hi) {
    std::vector<std::vector<int64_t>> meeting(dividers.size());
    for (std::size_t j = 0; j < dividers.size(); ++j) {
        const std::vector<double> &d = dividers[j];
        for (std::size_t k = 0; k + 1 < d.size(); ++k) {
            if (d[k + 1] >= lo[j] - numerics::kCellTolerance &&
                d[k] <= hi[j] + numerics::kCellTolerance) {
                meeting[j].push_back(int64_t(k));
            }
        }
    }
    return meeting;
}

/// Every row with one segment of each list, the first list fastest.
std::vector<std::vector<int64_t>> aux_combinations(const std::vector<std::vector<int64_t>> &lists) {
    std::vector<std::vector<int64_t>> rows = {{}};
    for (const std::vector<int64_t> &list : lists) {
        std::vector<std::vector<int64_t>> next;
        for (const int64_t k : list) {
            for (const std::vector<int64_t> &row : rows) {
                next.push_back(row);
                next.back().push_back(k);
            }
        }
        rows = std::move(next);
    }
    return rows;
}

/// Whether [lo, hi] leaves the state space in a dimension.
bool aux_leaves(const std::vector<std::vector<double>> &dividers, const std::vector<double> &lo,
                const std::vector<double> &hi) {
    for (std::size_t j = 0; j < dividers.size(); ++j) {
        if (lo[j] < dividers[j].front() || hi[j] > dividers[j].back()) {
            return true;
        }
    }
    return false;
}

/// The cells of the box [lo, hi] in the grid of the dividers.
IntersectingCells aux_cells(const Partition &C, const std::vector<double> &lo,
                            const std::vector<double> &hi) {
    // the segments that meet the box in every dimension
    const std::vector<std::vector<int64_t>> meeting = aux_meeting(C.dividers(), lo, hi);
    const auto n = static_cast<std::size_t>(C.dim());
    for (const std::vector<int64_t> &m : meeting) {
        if (m.empty()) {
            return {{-1}, {std::vector<int64_t>(n, -1)}, true};
        }
    }
    // all their combinations, in the order of the cell numbers, and the outside
    IntersectingCells result;
    result.segments = aux_combinations(meeting);
    result.cells = C.cell_indices(result.segments);
    if (aux_leaves(C.dividers(), lo, hi)) {
        result.cells.push_back(-1);
        result.segments.emplace_back(n, -1);
    }
    return result;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the dimensions differ or the enclosure of the set is empty or a batch.
void aux_check_inputs(const ContSet &S, int64_t dim) {
    if (!(S.dim() == dim)) {
        CORA_FAIL(Error::dimension_mismatch, "the set has dimension " + std::to_string(S.dim()) +
                                                 ", the partition " + std::to_string(dim));
    }
    const Interval box = S.interval();
    if (!(box.elem_rank() == 1 && box.inf().ndim() == 1 && !box.is_empty())) {
        CORA_FAIL(Error::not_supported, std::string("one nonempty set"));
    }
}

/// Raises if x is not a point of the dimension.
void aux_check_point(const Tensor &x, int64_t dim) {
    if (!(x.defined() && x.ndim() == 1 && x.size(0) == dim)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the point must be a vector (" + std::to_string(dim) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

IntersectingCells Partition::intersecting_cells(const ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, dim());
    }

    // 1. the interval enclosure of the set
    const Interval box = S.interval();
    // 2. the cells that it meets
    return aux_cells(*this, box.inf().data(), box.sup().data());
}

IntersectingCells Partition::intersecting_cells(const Tensor &x) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_point(x, dim());
    }

    // 1. the point as an interval
    return intersecting_cells(Interval(x, x));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
