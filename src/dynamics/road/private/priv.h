// priv - what the road functions share: index checks and the separation test of rectangles
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA indexes its arrays directly.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

/// Raises unless every index is one of 0, ..., count - 1; `what` names them.
void priv_check_indices(const std::vector<int64_t> &indices, int64_t count,
                        const std::string &what);

/// Raises unless the sizes of a rectangle are positive and finite.
void priv_check_rectangle(const Rectangle &body);

/// The corners of a rectangle, x and y by turns.
using Corners = std::array<double, 8>;

/// Four directions on which two rectangles are compared.
using Axes = std::array<std::array<double, 2>, 4>;

/// The least and largest projection of a rectangle on each axis.
struct Extent {
    std::array<double, 4> low, high;
};

/// The corners of a rectangle.
Corners priv_corners(const Rectangle &body);

/// The edge directions of rectangles of the two orientations.
Axes priv_axes(double first, double second);

/// The extent of the corners on the axes.
Extent priv_extent(const Corners &corners, const Axes &axes);

/// Whether no axis separates the two extents.
bool priv_meet(const Extent &a, const Extent &b);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
