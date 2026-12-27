// shades - polygons in shades of one color by their values
//
// The value 0 is not drawn; the others fall into 20 levels of the largest value, the color of a
// level being that share of the color, the rest white. The levels are layers from low to high, so
// that where polygons overlap the largest value is seen.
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
// See also: density

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's colormaps do this in CORA

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/plot/shades.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kLevels = 20; ///< the number of shades

/// The polygons by the level of their values: ceil(kLevels v / largest) - 1, none for the value 0.
std::vector<std::vector<Outline>> aux_levels(const std::vector<Outline> &polygons,
                                             const std::vector<double> &values, double largest) {
    std::vector<std::vector<Outline>> levels(static_cast<std::size_t>(kLevels));
    for (std::size_t i = 0; i < polygons.size(); ++i) {
        if (values[i] > 0) {
            const int level = int(std::ceil(kLevels * (values[i] / largest))) - 1;
            levels[std::size_t(std::clamp(level, 0, kLevels - 1))].push_back(polygons[i]);
        }
    }
    return levels;
}

/// The share s of the color c, the rest white.
Color aux_shade(const Color &c, double s) {
    return {1 - s * (1 - c.r), 1 - s * (1 - c.g), 1 - s * (1 - c.b)};
}

/// One layer per level that has polygons; the darkest has the label.
void aux_layers(Figure &fig, const std::vector<std::vector<Outline>> &levels,
                const PlotOptions &options) {
    const Color base = options.color.value_or(Color());
    for (std::size_t l = 0; l < levels.size(); ++l) {
        if (levels[l].empty()) {
            continue;
        }
        const Color shade = aux_shade(base, double(l + 1) / kLevels);
        const bool darkest = l + 1 == levels.size();
        Figure::Layer &layer =
            fig.add_polygons(levels[l], shade, shade, 0.0, darkest ? options.label : "", true);
        layer.zorder = options.zorder.value_or(1);
        layer.face_alpha = 1;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_shades(Figure &fig, const std::vector<Outline> &polygons,
                 const std::vector<double> &values, const PlotOptions &options) {
    // 1. the largest value
    const double largest = values.empty() ? 0 : *std::max_element(values.begin(), values.end());
    // 2. nothing to draw without one
    if (!(largest > 0)) {
        return;
    }
    // 3. the polygons of every level
    const std::vector<std::vector<Outline>> levels = aux_levels(polygons, values, largest);
    // 4. a layer per level, from low to high
    aux_layers(fig, levels, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
