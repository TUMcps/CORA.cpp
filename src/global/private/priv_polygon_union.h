// priv_polygon_union - the union of polygons as loops that a caller can rely on
//
// union_polygons hands the polygons back when the loops of their union stay open; a caller that
// would read them as loops asks union_closed_loops and gets nothing instead. nonzero_loops takes
// loops that may cross themselves or each other to the border of the points they wind around.
//
// Syntax:
//           std::optional<std::vector<Outline>> loops = union_closed_loops(polygons);
//           std::optional<std::vector<Outline>> loops = nonzero_loops(outlines);
//
// Inputs:
//           polygons - simple polygons that may overlap, touch or share edges
//           outlines - any closed loops
//
// Outputs:
//           loops - outer boundaries counter-clockwise, holes clockwise, unthinned
//
// See also: union_polygons, polygon_union.cpp

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declaration between polygon_union.cpp and the plots

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"

#include <optional>
#include <vector>

namespace cora {

/// The union of the polygons as closed loops; nothing if they do not close.
std::optional<std::vector<Outline>> union_closed_loops(const std::vector<Outline> &polygons);

/// The border of the points with a nonzero winding number, outer loops counter-clockwise; the
/// loops themselves where they are that already, nothing if the border does not close.
std::optional<std::vector<Outline>> nonzero_loops(const std::vector<Outline> &loops);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
