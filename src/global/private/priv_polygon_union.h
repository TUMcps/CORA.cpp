// priv_polygon_union - the union of polygons for callers that must know whether it closed
//
// union_polygons hands the polygons back when the loops of their union stay open; a caller that
// would read them as loops asks here and gets nothing instead.
//
// Syntax:
//           std::optional<std::vector<Outline>> loops = union_closed_loops(polygons);
//
// Inputs:
//           polygons - simple polygons that may overlap, touch or share edges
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

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
