// density - the density of reachable laws as shades of a color
//
// Every set gives its enclosing density on a grid of 20 x 20 points within its m-sigma box
// (ProbZonotope::enclosing_probability); a cell of the grid has the mean value of its corners.
//
// Syntax:
//           plot_density(fig, R, {0, 1});
//           plot_density(fig, R, {0, 1}, options, m);
//
// Inputs:
//           fig - the figure that receives the layers
//           R - the reachable laws of LinProbSys::reach
//           options - color, label, set, step and zorder are used; optional, default: gray
//           m - the densities are drawn within the m-sigma set; optional, default: 2.5
//
// Outputs:
//           fig - the figure with one layer per level
//
// See also: ProbZonotope::enclosing_probability, LinProbSys::reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/density.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "global/plot/shades.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Polygons with a value each.
struct Shaded {
    std::vector<Outline> polygons;
    std::vector<double> values;
};

/// Adds the cells of the grid of the density of P.
void aux_add_cells(const ProbZonotope &P, const std::vector<int64_t> &dims, double m, Shaded &out) {
    const auto [X, Y, V] = P.enclosing_probability(m, dims);
    const std::vector<double> x = X.data(), y = Y.data(), v = V.data();
    const auto rows = std::size_t(X.size(0)), cols = std::size_t(X.size(1));
    for (std::size_t i = 0; i + 1 < rows; ++i) {
        for (std::size_t j = 0; j + 1 < cols; ++j) {
            // the corners in their order around the cell
            const std::size_t c[4] = {i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1,
                                      (i + 1) * cols + j};
            Outline cell;
            double value = 0;
            for (const std::size_t k : c) {
                cell.push_back({x[k], y[k]});
                value += v[k] / 4;
            }
            out.polygons.push_back(cell);
            out.values.push_back(value);
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of plot_density are wrong.
void aux_check_inputs(const dynamics::ReachSet<ProbZonotope> &R, const PlotDims &dims,
                      const PlotOptions &options, double m) {
    if (dims.size() != 2) {
        CORA_FAIL(Error::wrong_value, std::string("a density is drawn over two dimensions"));
    }
    if (!(std::isfinite(m) && m > 0) || options.step < 1) {
        CORA_FAIL(Error::wrong_value, std::string("m must be positive and step at least 1"));
    }
    if (R.time_point.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("the reachable set has no sets"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot_density(Figure &fig, const dynamics::ReachSet<ProbZonotope> &R, const PlotDims &dims,
                  const PlotOptions &options, double m) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R, dims, options, m);
    }

    // 1. the sets over the steps or at the time points, every step-th
    const std::vector<ProbZonotope> &sets = options.set == "tp" ? R.time_point : R.time_interval;
    // 2. the cells of their grids and the densities there
    Shaded cells;
    // 3. of every set
    for (std::size_t k = 0; k < sets.size(); k += std::size_t(options.step)) {
        aux_add_cells(sets[k], dims, m, cells);
    }
    // 4. the shades
    priv_shades(fig, cells.polygons, cells.values, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
