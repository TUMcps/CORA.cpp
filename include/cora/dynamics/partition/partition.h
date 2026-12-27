// partition - a box cut into cells by dividers in each dimension
//
//           cell(k) = [d_1(k_1), d_1(k_1 + 1)] x ... x [d_n(k_n), d_n(k_n + 1)]
//
// Dimension j is cut at its dividers d_j into nr_of_segments[j] segments; a cell is a box of one
// segment per dimension. Cells are numbered 0, ..., nr_of_cells() - 1 with the first dimension
// fastest, their segments from 0 in each dimension; -1 stands for the outside of the state space
// (docs/cora-differences.md).
//
// Syntax:
//           Partition C(I, segments);
//           Partition C(bounds, segments);
//           Partition C(dividers);
//
// Inputs:
//           I - the state space, a bounded interval of dimension n
//           bounds - the state space as a matrix (n, 2) of lower and upper bounds
//           segments - the number of segments of each dimension, each at least 1
//           dividers - for each dimension its finite dividers, at least two, not decreasing
//
// Outputs:
//           C - the partition
//
// See also: cora/sets/interval/interval.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/partition.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The cells a set may meet.
struct IntersectingCells {
    /// The numbers of the cells in increasing order, then -1 if the set leaves the state space;
    /// {-1} if a dimension has no cell that meets it.
    std::vector<int64_t> cells;
    /// The segments of the same cells, one row each (all -1 for the outside).
    std::vector<std::vector<int64_t>> segments;
    /// Whether a dimension has no cell that meets the set.
    bool error = false;
};

/// The share of a set in the cells of a partition, by volume.
struct CellShares {
    /// -1 for the outside, then the cells that hold a part of the set of positive volume.
    std::vector<int64_t> cells;
    /// The share outside, then the share of every cell 0, ..., nr_of_cells() - 1.
    std::vector<double> shares;
};

/// A box cut into cells by dividers in each dimension.
class Partition {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<std::vector<double>> dividers_; ///< the dividers of every dimension
    Tensor like_;                               ///< the dtype and backend of the sets built

  public:
    // Construction --------------------------------------------------------------------------------

    /// The bounded interval I cut evenly into segments[j] segments in dimension j.
    Partition(const sets::Interval &I, const std::vector<int64_t> &segments);

    /// The box of the bounds (n, 2), lower and upper, cut evenly.
    Partition(const Tensor &bounds, const std::vector<int64_t> &segments);

    /// The partition cut at the given dividers of each dimension.
    explicit Partition(std::vector<std::vector<double>> dividers);


    // Basic ---------------------------------------------------------------------------------------

    /// The dimension n.
    int64_t dim() const noexcept { return static_cast<int64_t>(dividers_.size()); }

    /// The dividers of every dimension.
    const std::vector<std::vector<double>> &dividers() const noexcept { return dividers_; }

    /// The number of segments of every dimension.
    std::vector<int64_t> nr_of_segments() const;

    /// The state space, from the first to the last divider of every dimension.
    sets::Interval intervals() const;


    // Operations ----------------------------------------------------------------------------------

    /// The centers of the cells; none if one of them is not a cell.
    std::vector<Tensor> cell_center(const std::vector<int64_t> &cells) const;

    /// The number of the cell of each row of segments; -1 if a segment is out of range.
    std::vector<int64_t> cell_indices(const std::vector<std::vector<int64_t>> &segments) const;

    /// The boxes of the cells given, all by default; numbers that are no cell are left out.
    std::vector<sets::Interval>
    cell_intervals(const std::optional<std::vector<int64_t>> &cells = std::nullopt) const;

    /// The boxes of the cells as polytopes, all by default.
    std::vector<sets::Polytope>
    cell_polytopes(const std::optional<std::vector<int64_t>> &cells = std::nullopt) const;

    /// The segments of each cell, one row per cell.
    std::vector<std::vector<int64_t>> cell_segments(const std::vector<int64_t> &cells) const;

    /// The boxes of the cells as zonotopes, all by default.
    std::vector<sets::Zonotope>
    cell_zonotopes(const std::optional<std::vector<int64_t>> &cells = std::nullopt) const;

    /// The partition as data, for display and JSON.
    Record record() const;

    /// The block that operator<< prints: the state space, the segments and the dividers.
    std::string display() const;

    /// The share of the volume of a set in every cell and outside of the state space.
    CellShares exact_intersecting_cells(const sets::ContSet &S) const;

    /// The cells that the interval enclosure of a set may meet, within 1e-12.
    IntersectingCells intersecting_cells(const sets::ContSet &S) const;

    /// The cells that the point x (n) may lie in, within 1e-12.
    IntersectingCells intersecting_cells(const Tensor &x) const;

    /// The number of cells.
    int64_t nr_of_cells() const;
};

/// Prints the block of the partition (display).
std::ostream &operator<<(std::ostream &out, const Partition &C);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
