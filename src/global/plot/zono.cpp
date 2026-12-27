// zono - a constrained zonotope beside the zonotope of its center and generators
//
// The zonotope without the constraints (unfilled by default), then the constrained zonotope on it.
//
// Syntax:
//           plot_zono(fig, cz, dims);
//           plot_zono(fig, cz, dims, options_zonotope, options_constrained);
//
// Inputs:
//           cz - a constrained zonotope
//           dims - the dimensions drawn
//
// Outputs:
//           fig - the figure with the two layers
//
// See also: plot

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/plotZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::plotting {


// ===========================================  MAIN  =========================================== //

void plot_zono(Figure &fig, const sets::ConZonotope &cz, const PlotDims &dims,
               const PlotOptions &zonotope, const PlotOptions &constrained) {
    // 1. the zonotope without the constraints
    plot(fig, sets::Zonotope(cz.c(), cz.generators()), dims, zonotope);
    // 2. the constrained zonotope on it
    plot(fig, cz, dims, constrained);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
