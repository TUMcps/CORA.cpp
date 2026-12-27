// density - plots whose shade is a probability or a density
//
// The color of a place is mixed with white by its value over the largest value drawn, in 20 levels:
// the darker, the likelier. Reachable laws show the largest density of their sets, as if seen from
// above.
//
// Syntax:
//           plot_density(fig, R, {0, 1});
//           plot_density(fig, R, {0, 1}, options, m);
//           plot_probability(fig, chain, p, {0, 1});
//           plot_probability(fig, chain, p, {0, 1}, options);
//           FigureGrid grid = plot_transitions(chain, input, cell, runs, R);
//
// Inputs:
//           fig - the figure that receives the layers
//           R - the reachable laws of LinProbSys::reach
//           options - PlotOptions: color, label, set, step and zorder are used; optional
//           chain - a Markov chain
//           p - a probability of its states, or of the pairs of state and input
//           input - the number of an input
//           cell - the number of the cell the transitions start from
//           runs - trajectories from the cell, drawn over the partition; optional
//           m - the densities are drawn within the m-sigma set; optional, default: 2.5
//
// Outputs:
//           fig - the figure with one layer per level
//           grid - three figures side by side: the runs, the transitions at the end of a step and
//             those over it
//
// See also: plot.h, cora/dynamics/lin_prob_sys/lin_prob_sys.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/plot.m
// CORA: discrDynamics/@markovchain/plotP.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

#include <cstdint>
#include <vector>

namespace cora::plotting {

/// The largest density of the laws of R over the plane of two dimensions, as shades of a color.
void plot_density(Figure &fig, const dynamics::ReachSet<sets::ProbZonotope> &R,
                  const PlotDims &dims = {0, 1}, const PlotOptions &options = {}, double m = 2.5);

/// The probability of the cells of a Markov chain over the plane of two dimensions, as shades of a
/// color; the outside is not drawn.
void plot_probability(Figure &fig, const dynamics::MarkovChain &chain, const Tensor &p,
                      const PlotDims &dims = {0, 1}, const PlotOptions &options = {});

/// The transitions of a Markov chain from a cell with an input: the runs and the reachable sets
/// they were built from, and the probabilities at the end of a step and over it.
FigureGrid plot_transitions(const dynamics::MarkovChain &chain, int64_t input, int64_t cell,
                            const std::vector<dynamics::Trajectory> &runs = {},
                            const std::vector<dynamics::ReachSet<>> &R = {});

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
