// priv_plot - the parts of plot that the plots of single classes share
//
// The colors of a set, its polygons or faces, and the plot that the generic plot of a set hands
// over, that of a level set.
//
// Syntax:
//           SetColors colors = priv_set_colors(fig, options);
//           std::vector<Outline> polygons = priv_polygons(S, dims);
//           std::vector<std::vector<Point3>> faces = priv_faces(S, dims);
//
// See also: plot.cpp, level_set.cpp

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations between the files of cora::plotting

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/sets/level_set/level_set.h"

#include <array>
#include <vector>

namespace cora::plotting {

/// The edge, the fill and the opacity of a set.
struct SetColors {
    Color edge, face;
    double alpha;
};

/// The width of the band of an unbounded region; raises Error::wrong_value unless it is above 0.
double priv_band_width(const PlotOptions &options);

/// The faces and outlines of filled polygons with a band (band.cpp).
Figure::RegionShape priv_banded_polygons(const Figure::Layer &layer,
                                         const std::array<double, 2> &widths);

/// The colors of the options, else those of the scheme.
SetColors priv_set_colors(Figure &fig, const PlotOptions &options);

/// The outlines of S in the two (or one) dimensions.
std::vector<Outline> priv_polygons(const sets::ContSet &S, const PlotDims &dims);

/// The faces of S in three dimensions.
std::vector<std::vector<Point3>> priv_faces(const sets::ContSet &S, const PlotDims &dims);

/// The region of a level set of the plane, by contours on a grid (level_set.cpp).
void priv_add_level_set(Figure &fig, const sets::LevelSet &L, const PlotDims &dims,
                        const SetColors &colors, const PlotOptions &options);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
