// road - plots of roads, of vehicles on them and of distributions over a partition
//
// Syntax:
//           plot(fig, R, p, dev, options);
//           plot_path(fig, R, segments, options);
//           plot_lanes(fig, R, count);
//           plot_crossing(fig, R, first, second);
//           plot_vehicle(fig, R, segment, deviation, body, options);
//           plot_histogram(fig, C, p, options);
//           plot_histogram_bars(fig, C, p, options);
//
// Inputs:
//           fig - the figure
//           R - a road
//           p - the probability of its segments (N), or of the cells of C
//           dev - the probability of its deviation segments (D); default: (1, 2, 3, 3.5, 3,
//                 2, 1) / 15.5 of a road with 7 deviation segments
//           body - the set of a vehicle about the origin, two-dimensional
//           C - a partition of dimension 1
//
// Outputs:
//           fig - the figure with the new layers
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plot.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::plotting {

/// What road plots can set beyond the color: the shade of probability 1 and the segments drawn.
struct RoadPlotOptions {
    /// The color of the shading, default blue; gray for the body of a vehicle.
    PlotOptions style = {};
    /// The factor on p(i) dev(d) that gives the opacity; default: 1 / (1.02 max p max dev).
    std::optional<double> normalization = std::nullopt;
    /// The segments drawn; default: those with a positive probability.
    std::optional<std::vector<int64_t>> segments = std::nullopt;
};

/// Every deviation segment of every probable segment, shaded by p(i) dev(d).
void plot(Figure &fig, const dynamics::Road &R, const Tensor &p,
          const std::optional<Tensor> &dev = std::nullopt, const RoadPlotOptions &options = {});

/// The line through the start points of the segments given, all by default; black unless colored.
void plot_path(Figure &fig, const dynamics::Road &R,
               const std::optional<std::vector<int64_t>> &segments = std::nullopt,
               const PlotOptions &options = {});

/// The borders of three lanes to the right of the first `count` segments, the inner ones dashed.
void plot_lanes(Figure &fig, const dynamics::Road &R, int64_t count);

/// The borders of the two lanes of a road with a crossing: the segments before `first` and from
/// `second` on, so that the lanes are open between them.
void plot_crossing(Figure &fig, const dynamics::Road &R, int64_t first, int64_t second);

/// The body turned by the heading and moved to the center of a deviation segment.
void plot_vehicle(Figure &fig, const dynamics::Road &R, int64_t segment, int64_t deviation,
                  const sets::ContSet &body, const PlotOptions &options = {});

/// The probabilities of the cells of a partition of dimension 1 as steps.
void plot_histogram(Figure &fig, const dynamics::Partition &C, const Tensor &p,
                    const PlotOptions &options = {});

/// The probabilities of the cells of a partition of dimension 1 as gray bars.
void plot_histogram_bars(Figure &fig, const dynamics::Partition &C, const Tensor &p,
                         const PlotOptions &options = {});

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
