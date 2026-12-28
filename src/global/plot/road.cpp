// road - plots of roads and of vehicles on them
//
// Syntax:
//           plot(fig, R, p, dev, options);
//           plot_path(fig, R, segments, options);
//           plot_lanes(fig, R, count);
//           plot_crossing(fig, R, first, second);
//           plot_vehicle(fig, R, segment, deviation, body, options);
//
// Inputs:
//           fig - the figure
//           R - a road
//           p - the probability of its segments (N)
//           dev - the probability of its deviation segments (D)
//           body - a two-dimensional set about the origin
//
// Outputs:
//           fig - the figure with the new layers
//
// See also: cora/global/plot/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plot.m
// CORA: discrDynamics/ProbOccupancyPrediction/plotPositionDistribution.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plotPath.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plot3Lanes.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plotCrossing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plotVehSeg.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/road.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// What Is Drawn -----------------------------------------------------------------------------------

/// The smallest probability of a segment drawn and the smallest opacity.
constexpr double kShown = 1e-4, kFaintest = 1e-6; // NOLINT(tolerance): what a plot shows

/// The segments drawn: those given, else those of positive probability; of them, those above 1e-4.
std::vector<int64_t> aux_segments(const std::vector<double> &p, const RoadPlotOptions &options) {
    std::vector<int64_t> all(p.size());
    std::iota(all.begin(), all.end(), int64_t{0});
    std::vector<int64_t> drawn;
    for (const int64_t i : options.segments.value_or(all)) {
        if (p[std::size_t(i)] > kShown) {
            drawn.push_back(i);
        }
    }
    return drawn;
}

/// The line at the lateral offset (in widths to the right) through the points [first, last).
std::vector<Point> aux_border(const dynamics::Road &R, int64_t first, int64_t last, double offset) {
    const std::vector<double> xy = R.points().data();
    const std::vector<double> a = R.angles().data();
    std::vector<Point> line;
    for (auto k = std::size_t(first); k < std::size_t(last); ++k) {
        const double across = a[k] - 0.5 * std::numbers::pi;
        line.push_back({xy[2 * k] + offset * R.width() * std::cos(across),
                        xy[2 * k + 1] + offset * R.width() * std::sin(across)});
    }
    return line;
}

/// One border as a black line, dashed or solid.
void aux_draw(Figure &fig, std::vector<Point> line, bool dashed) {
    fig.add_polyline(std::move(line), Color(), 1.0, "").dashed = dashed;
}


/// The deviation probabilities that are drawn if none are given, for 7 deviation segments.
Tensor aux_default_deviation(const Tensor &like) {
    std::vector<double> d{1.0, 2.0, 3.0, 3.5, 3.0, 2.0, 1.0};
    for (double &v : d) {
        v /= 15.5;
    }
    return Tensor::like(like, d, {7});
}


/// The start points of the segments given, all by default.
std::vector<Point> aux_points(const dynamics::Road &R,
                              const std::optional<std::vector<int64_t>> &segments) {
    const std::vector<double> xy = R.points().data();
    std::vector<int64_t> all(std::size_t(R.nr_of_segments()));
    std::iota(all.begin(), all.end(), int64_t{0});
    std::vector<Point> line;
    for (const int64_t k : segments.value_or(all)) {
        line.push_back({xy[2 * std::size_t(k)], xy[2 * std::size_t(k) + 1]});
    }
    return line;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless every segment is one of the road.
void aux_check_segments(const dynamics::Road &R, const std::vector<int64_t> &segments) {
    for (const int64_t i : segments) {
        if (i < 0 || i >= R.nr_of_segments()) {
            CORA_FAIL(Error::out_of_domain, "no such segment of the road");
        }
    }
}

/// Raises unless the probabilities fit the road.
void aux_check_inputs(const dynamics::Road &R, const Tensor &p, const Tensor &dev,
                      const RoadPlotOptions &options) {
    if (!(p.ndim() == 1 && p.size(0) == R.nr_of_segments())) {
        CORA_FAIL(Error::dimension_mismatch, "one probability per segment of the road");
    }
    if (!(dev.ndim() == 1 && dev.size(0) == R.nr_of_deviations())) {
        CORA_FAIL(Error::dimension_mismatch, "one probability per deviation segment");
    }
    aux_check_segments(R, options.segments.value_or(std::vector<int64_t>{}));
}

/// Raises unless first and second count segments of the road.
void aux_check_counts(const dynamics::Road &R, int64_t first, int64_t second) {
    const int64_t n = R.nr_of_segments();
    if (!(first >= 0 && first <= n && second >= 0 && second <= n)) {
        CORA_FAIL(Error::out_of_domain, "the numbers of segments must be in [0, N]");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot(Figure &fig, const dynamics::Road &R, const Tensor &p, const std::optional<Tensor> &given,
          const RoadPlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R, p, given.value_or(aux_default_deviation(p)), options);
    }

    // 1. the factor from probability to opacity
    const Tensor dev = given.value_or(aux_default_deviation(p));
    const std::vector<double> ps = p.data(), ds = dev.data();
    const double largest =
        *std::max_element(ps.begin(), ps.end()) * *std::max_element(ds.begin(), ds.end());
    // 2. the opacity of probability 1
    const double norm = options.normalization.value_or(1.0 / (1.02 * largest));
    // 3. one shaded quadrilateral per deviation segment of the segments drawn
    PlotOptions shade = options.style;
    shade.color = shade.color.value_or(Color("CORA:blue"));
    // 4. the segments drawn
    for (const int64_t i : aux_segments(ps, options)) {
        for (int64_t d = 0; d < R.nr_of_deviations(); ++d) {
            const double alpha = ps[std::size_t(i)] * norm * ds[std::size_t(d)];
            shade.face_alpha = std::clamp(alpha, kFaintest, 1.0);
            shade.line_width = 0.0;
            plot(fig, R.segment_polytope(i, d), {0, 1}, shade);
        }
    }
}

void plot_path(Figure &fig, const dynamics::Road &R,
               const std::optional<std::vector<int64_t>> &segments, const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_segments(R, segments.value_or(std::vector<int64_t>{}));
    }

    // 1. the points of the segments as a line
    std::vector<Point> line = aux_points(R, segments);
    // 2. drawn black unless a color is given
    fig.add_polyline(std::move(line), options.color.value_or(Color()),
                     options.line_width.value_or(1.0), options.label);
}

void plot_lanes(Figure &fig, const dynamics::Road &R, int64_t count) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_counts(R, count, 0);
    }

    // 1. the two outer borders and the two between the lanes
    for (const double offset : {-0.5, 0.5, 1.5, 2.5}) {
        aux_draw(fig, aux_border(R, 0, count, offset), offset > -0.5 && offset < 2.5);
    }
}

void plot_crossing(Figure &fig, const dynamics::Road &R, int64_t first, int64_t second) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_counts(R, first, second);
    }

    // 1. the borders before and after the gap
    for (const auto &[from, to] : {std::pair<int64_t, int64_t>{0, first},
                                   std::pair<int64_t, int64_t>{second, R.nr_of_segments()}}) {
        for (const double offset : {-1.5, -0.5, 0.5}) {
            aux_draw(fig, aux_border(R, from, to, offset), offset == -0.5);
        }
    }
}

void plot_vehicle(Figure &fig, const dynamics::Road &R, int64_t segment, int64_t deviation,
                  const ContSet &body, const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        if (!(body.dim() == 2)) {
            CORA_FAIL(Error::dimension_mismatch, "the body of a vehicle is two-dimensional");
        }
    }

    // 1. the body turned by the heading, at the center of the deviation segment
    const auto [center, angle] = R.segment_pose(segment, deviation);
    const double c = std::cos(angle), s = std::sin(angle);
    const Set turned = body.linear_map(Tensor::like(center, {c, -s, s, c}, {2, 2}));
    // 2. moved and drawn
    plot(fig, *turned->minus(center * -1.0), {0, 1}, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
