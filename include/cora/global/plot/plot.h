// plot - draws sets, reachable sets, specifications and trajectories into a figure
//
// The set is projected onto one, two or three dimensions, its vertices are
// computed, and the vertices are drawn with the plot options. This is the one place that decides
// how things look (the color scheme, the order of colors, widths, what lies on top); the SVG and
// TikZ writers of Figure and the matplotlib wrapper of the Python package only draw what it
// decided. A new set class is plotted once it implements `vertices` and `project`: the ordered
// outline in two dimensions, the faces of their hull in three; one dimension uses `interval`.
//
// Syntax:
//           plot(X0, {0, 1});
//           plot(R, {0, 1}, {.label = "reachable set"});
//           plot(X0, {0, 1, 2});
//           plot(spec, {0, 1});
//           plot(x, {0, 1});
//           plot_over_time(R, 0);
//           plot_over_time(T, 0);
//           figure().save("figure.svg");
//           figure().save_tikz("figure.tikz");
//           use_cora_colors("CORA:contDynamics");
//           plot(fig, R, {0, 1});
//
// See also: cora/global/plot/figure.h, cora/global/plot/color.h, cora/sets/cont_set/cont_set.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@contSet/plot.m
// CORA: contSet/@contSet/plot1D.m
// CORA: contSet/@contSet/plot2D.m
// CORA: contSet/@contSet/plot3D.m
// CORA: contSet/@contSet/plotRandPoint.m
// CORA: contSet/@contSet/projVertices.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/specification/specification.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {
class ConPolyZono;
class ConZonotope;
class PolyZonotope;
class Polytope;
class ProbZonotope;
class Taylm;
} // namespace cora::sets

namespace cora::plotting {
// Options -----------------------------------------------------------------------------------------

/// The dimensions to plot (0-based): `{0, 1}`, `{2}`, or a vector. Unlike a plain vector it is not
/// built from two pointers, so that `{.label = "S", .color = "CORA:red"}` can only mean options.
class PlotDims {
  public:
    /// The dimensions to plot, as a list.
    PlotDims(std::initializer_list<int64_t> dims) : dims_(dims) {}
    // NOLINTNEXTLINE(google-explicit-constructor): a vector of dimensions is passed as it is
    PlotDims(std::vector<int64_t> dims) : dims_(std::move(dims)) {}
    // NOLINTNEXTLINE(google-explicit-constructor): the plot code reads the dimensions as a vector
    operator const std::vector<int64_t> &() const { return dims_; }

    /// The number of dimensions.
    size_t size() const { return dims_.size(); }

    /// The dimension at an index.
    int64_t operator[](size_t i) const { return dims_[i]; }

    /// The first dimension.
    auto begin() const { return dims_.begin(); }

    /// The end of the dimensions.
    auto end() const { return dims_.end(); }

  private:
    std::vector<int64_t> dims_;
};

namespace detail {
/// The first member of PlotOptions: it takes no value, so braces with numbers (`{0, 1}`) are never
/// options and the dimensions may be left out (`plot(fig, S, {.label = "S"})`).
struct OptionsOnlyByName {};
} // namespace detail

/// What a plot looks like; anything left out takes the default for what is drawn. The options
/// are named after Color, FaceColor, EdgeColor, FaceAlpha, LineWidth, Unify and Set of the
/// MATLAB plot.
struct PlotOptions {
    /// Not an option; it keeps positional braces from being taken as options.
    detail::OptionsOnlyByName by_name = {};

    /// Legend entry; none if empty.
    std::string label = "";

    /// The color of a set: its outline and, unless `face_color` is given, its fill; of trajectories
    /// their lines; of a reachable set its fill. A color name converts implicitly, e.g.
    /// `{.color = "CORA:red"}`.
    std::optional<Color> color = std::nullopt;

    /// The fill of a set, if it is to differ from its outline (which then stays black), and the
    /// outline if it is to differ from the fill.
    std::optional<Color> face_color = std::nullopt, edge_color = std::nullopt;

    /// The opacity of the fill of a set, 0 to 1: 0.2 for a filled set, except the white of an
    /// initial set and reachable sets, which are opaque.
    std::optional<double> face_alpha = std::nullopt;

    /// The width of lines and outlines in pixels.
    std::optional<double> line_width = std::nullopt;

    /// Whether the sets of a reachable set are drawn as their union.
    bool unify = true;

    /// Whether a set or reachable set is filled; false leaves it as an outline.
    bool filled = true;

    /// Add a copy of the edge of every set, reachable set and specification region as a layer of
    /// its own above all other layers, so that later plots cannot hide it: dashed, in the same
    /// color and width, without a legend entry. The layer itself is drawn as without the option.
    bool edge_overlay = false;

    /// Unbounded regions (the polytope of a specification, and halfspaces): how far inwards from
    /// the edge they are filled, in fractions of the axes along the normal of the edge, such as
    /// 0.05 for a band that only shows the side; > 0, default infinity, which fills them. Bounded
    /// sets are always filled.
    double band_width = std::numeric_limits<double>::infinity();

    /// Where the layers lie in the stack: the higher on top. Default: by what is drawn (regions 0,
    /// reachable sets 1, their time points 2, sets 3, lines and points 4, edge overlays 5).
    std::optional<int> zorder = std::nullopt;

    /// Reachable sets: which sets are drawn, "ti" (the time-interval sets) or "tp" (the time-point
    /// sets).
    std::string set = "ti";

    /// Reachable sets: also draw the time-point sets as dotted outlines, and every `step`-th set
    /// only; `num_colors` and `cidx` shade several results from light to full blue (with the
    /// scheme "CORA:contDynamics"), as in `cora_color("CORA:reachSet", num_colors, cidx)`.
    bool time_points = false;
    /// The step of the reachable sets that are drawn.
    int step = 1;
    /// The number of colors of the gradient.
    int num_colors = 1;
    /// The index of the first color.
    int cidx = 1;
};

/// Chooses the colors of everything plotted afterwards: "CORA:default" (the next color of the
/// default order, filled) or "CORA:contDynamics".
void use_cora_colors(const std::string &scheme);


// Plots -------------------------------------------------------------------------------------------

/// The set S projected onto the dimensions `dims` (0-based), into the figure `fig`: one dimension
/// is a bar on the x axis, two a polygon, three the faces of a polytope.
void plot(Figure &fig, const sets::ContSet &S, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// The set of Taylor models (one per coordinate) as their polynomial zonotope.
void plot(Figure &fig, const std::vector<sets::Taylm> &T, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// Every inequality of P as its own faint region, see halfspaces.cpp.
void plot_halfspaces(Figure &fig, const sets::Polytope &P, const PlotDims &dims = {0, 1},
                     const PlotOptions &options = {});

/// The zonotope of the center and generators of cz, then cz, see zono.cpp.
void plot_zono(Figure &fig, const sets::ConZonotope &cz, const PlotDims &dims = {0, 1},
               const PlotOptions &zonotope = {.filled = false},
               const PlotOptions &constrained = {});

/// The set as the zonotopes of its pieces after `splits` halvings, see splits.cpp.
void plot_splits(Figure &fig, const sets::PolyZonotope &pz, int splits,
                 const PlotDims &dims = {0, 1}, const PlotOptions &options = {});

/// The same of a constrained polynomial zonotope: the pieces that meet the constraints.
void plot_splits(Figure &fig, const sets::ConPolyZono &cpz, int splits,
                 const PlotDims &dims = {0, 1}, const PlotOptions &options = {});

/// The same of a constrained zonotope.
void plot_splits(Figure &fig, const sets::ConZonotope &cz, int splits,
                 const PlotDims &dims = {0, 1}, const PlotOptions &options = {});

/// The enclosing density of a probabilistic zonotope as a surface, see probability.cpp.
void plot(Figure &fig, const sets::ProbZonotope &P, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// The density of a probabilistic zonotope along its longest generator, see probability.cpp.
void plot_single_gen(Figure &fig, const sets::ProbZonotope &P, const std::string &type = "solid",
                     std::optional<double> m = std::nullopt, const PlotOptions &options = {});

/// The time-interval sets of R (two dimensions, one region; three, their faces).
template <class S>
void plot(Figure &fig, const dynamics::ReachSet<S> &R, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// The dimension `dim` of R over time: each set is drawn as a rectangle from its time interval and
/// its range, the time-point sets are vertical lines. Needs R.time_step, or the step times R.time
/// of an adaptive step size.
template <class S>
void plot_over_time(Figure &fig, const dynamics::ReachSet<S> &R, int64_t dim = 0,
                    const PlotOptions &options = {});

/// The dimension `dim` of trajectories as `LinearSys::simulate` returns them over time, with
/// `time_step` between two points: a line per trajectory.
void plot_over_time(Figure &fig, const std::vector<Tensor> &x, int64_t dim, double time_step,
                    const PlotOptions &options = {});

/// The dimension `dim` of trajectories over their times T.t(): a line per trajectory and
/// realization (the dense output of simulate is drawn as it is, not at a mean step).
void plot_over_time(Figure &fig, const dynamics::Trajectory &T, int64_t dim = 0,
                    const PlotOptions &options = {});

/// N random points of S on the two dimensions `dims`, as dots, drawn with rng.
void plot_rand_point(Figure &fig, const sets::ContSet &S, const PlotDims &dims, int64_t N, Rng &rng,
                     const PlotOptions &options = {});

/// The same from a fresh Rng(kSeed): the points are the same at each call.
void plot_rand_point(Figure &fig, const sets::ContSet &S, const PlotDims &dims, int64_t N,
                     const PlotOptions &options = {});

/// The region a specification forbids, shaded up to the limits of the figure: the outside of
/// each halfspace of a safe set, the halfspace of an unsafe set.
void plot(Figure &fig, const specification::Specification &spec, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// Draws the cells of a partition on two dimensions, all cells by default, in light gray.
void plot(Figure &fig, const dynamics::Partition &C, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {},
          const std::optional<std::vector<int64_t>> &cells = std::nullopt);

/// Trajectories as `LinearSys::simulate` returns them, x[k] the points (N, n) at time k: a line
/// per trajectory.
void plot(Figure &fig, const std::vector<Tensor> &x, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// Points as rows (N, n), as `rand_point` returns them.
void plot(Figure &fig, const Tensor &points, const PlotDims &dims = {0, 1},
          const PlotOptions &options = {});

/// The trajectories of simulate into a figure, as the points per time point.
inline void plot(Figure &fig, const dynamics::Trajectory &T, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(fig, T.points(), dims, options);
}


// Without Dimensions ------------------------------------------------------------------------------

// Each plot on the first two dimensions: plot(fig, S, {.label = "S"}).

/// Plots a set into a figure, in the first two dimensions.
inline void plot(Figure &fig, const sets::ContSet &S, const PlotOptions &options) {
    plot(fig, S, {0, 1}, options);
}

/// Plots a reachable set into a figure, in the first two dimensions.
template <class S>
inline void plot(Figure &fig, const dynamics::ReachSet<S> &R, const PlotOptions &options) {
    plot(fig, R, {0, 1}, options);
}

/// Plots a specification into a figure.
inline void plot(Figure &fig, const specification::Specification &spec,
                 const PlotOptions &options) {
    plot(fig, spec, {0, 1}, options);
}

/// Plots a list of trajectories into a figure.
inline void plot(Figure &fig, const std::vector<Tensor> &x, const PlotOptions &options) {
    plot(fig, x, {0, 1}, options);
}

/// Plots points into a figure.
inline void plot(Figure &fig, const Tensor &points, const PlotOptions &options) {
    plot(fig, points, {0, 1}, options);
}


// The Current Figure ------------------------------------------------------------------------------

// The same into the current figure().

/// Plots a set into the current figure, in the dimensions dims.
inline void plot(const sets::ContSet &S, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(figure(), S, dims, options);
}

/// Plots a reachable set into the current figure, in the dimensions dims.
template <class S>
inline void plot(const dynamics::ReachSet<S> &R, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(figure(), R, dims, options);
}

/// Plots a specification into the current figure, in the dimensions dims.
inline void plot(const specification::Specification &spec, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(figure(), spec, dims, options);
}

/// Plots a list of trajectories into the current figure, in the dimensions dims.
inline void plot(const std::vector<Tensor> &x, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(figure(), x, dims, options);
}

/// Plots points into the current figure, in the dimensions dims.
inline void plot(const Tensor &points, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(figure(), points, dims, options);
}

// The same without dimensions: the sets, the reachable sets and the trajectories.

/// Plots a set into the current figure, with options.
inline void plot(const sets::ContSet &S, const PlotOptions &options) { plot(figure(), S, options); }

/// Plots a reachable set into the current figure, with options.
template <class S>
inline void plot(const dynamics::ReachSet<S> &R, const PlotOptions &options) {
    plot(figure(), R, options);
}

/// Plots a specification into the current figure, with options.
inline void plot(const specification::Specification &spec, const PlotOptions &options) {
    plot(figure(), spec, options);
}

/// Plots a list of trajectories into the current figure, with options.
inline void plot(const std::vector<Tensor> &x, const PlotOptions &options) {
    plot(figure(), x, options);
}

/// Plots points into the current figure, with options.
inline void plot(const Tensor &points, const PlotOptions &options) {
    plot(figure(), points, options);
}

/// Plots the trajectories of simulate into the current figure, in the dimensions dims.
inline void plot(const dynamics::Trajectory &T, const PlotDims &dims = {0, 1},
                 const PlotOptions &options = {}) {
    plot(figure(), T, dims, options);
}

/// Plots the trajectories of simulate into the current figure, with options.
inline void plot(const dynamics::Trajectory &T, const PlotOptions &options) {
    plot(figure(), T, {0, 1}, options);
}

// Over time, and random points, likewise.

/// The dimension dim of a reachable set over time, into the current figure.
template <class S>
inline void plot_over_time(const dynamics::ReachSet<S> &R, int64_t dim = 0,
                           const PlotOptions &options = {}) {
    plot_over_time(figure(), R, dim, options);
}

/// The dimension dim of trajectories over time, into the current figure.
inline void plot_over_time(const dynamics::Trajectory &T, int64_t dim = 0,
                           const PlotOptions &options = {}) {
    plot_over_time(figure(), T, dim, options);
}

/// Plots N random points of a set into a figure, in the dimensions dims.
inline void plot_rand_point(const sets::ContSet &S, const PlotDims &dims, int64_t N, Rng &rng,
                            const PlotOptions &options = {}) {
    plot_rand_point(figure(), S, dims, N, rng, options);
}

/// The same from a fresh Rng(kSeed): the points are the same at each call.
inline void plot_rand_point(const sets::ContSet &S, const PlotDims &dims, int64_t N,
                            const PlotOptions &options = {}) {
    plot_rand_point(figure(), S, dims, N, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
