// shades - polygons in shades of one color by their values
//
// Syntax:
//           priv_shades(fig, polygons, values, options);
//
// Inputs:
//           fig - the figure that receives the layers
//           polygons - the polygons
//           values - a value per polygon, not negative
//           options - the options of the plot: color, label and zorder
//
// Outputs:
//           fig - the figure with one layer per level of the values, the largest on top
//
// See also: cora/global/plot/density.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's colormaps do this in CORA

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"

#include <vector>

namespace cora::plotting {

/// Adds the polygons to the figure, one layer per level of the values.
void priv_shades(Figure &fig, const std::vector<Outline> &polygons,
                 const std::vector<double> &values, const PlotOptions &options);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
