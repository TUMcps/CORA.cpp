// density - plots whose shade is a probability or a density
//
// The color of a place is mixed with white by its value over the largest value drawn, in 20 levels:
// the darker, the likelier. Reachable laws show the largest density of their sets, as if seen from
// above.
//
// Syntax:
//           plot_density(fig, R, {0, 1});
//           plot_density(fig, R, {0, 1}, options, m);
//
// Inputs:
//           fig - the figure that receives the layers
//           R - the reachable laws of LinProbSys::reach
//           options - PlotOptions: color, label, set, step and zorder are used; optional
//           m - the densities are drawn within the m-sigma set; optional, default: 2.5
//
// Outputs:
//           fig - the figure with one layer per level
//
// See also: plot.h, cora/dynamics/lin_prob_sys/lin_prob_sys.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/plot.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

namespace cora::plotting {

/// The largest density of the laws of R over the plane of two dimensions, as shades of a color.
void plot_density(Figure &fig, const dynamics::ReachSet<sets::ProbZonotope> &R,
                  const PlotDims &dims = {0, 1}, const PlotOptions &options = {}, double m = 2.5);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
