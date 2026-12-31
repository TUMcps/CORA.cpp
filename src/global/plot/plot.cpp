// plot - draws sets, reachable sets, specifications, trajectories and points into a figure
//
// The set is projected onto the chosen dimensions and its vertices drawn: in two dimensions as the
// polygon of its ordered outline (non-convex for a non-convex set), in three as the faces of their
// convex hull, in one as a bar; the colors come from the options, else from the scheme of
// use_cora_colors. A reachable set draws its time-interval sets ("ti") or time-point sets ("tp"),
// every step-th one; plot_over_time draws a dimension against time (a rectangle per time-interval
// set, a line per trajectory). A specification is red if unsafe, green if safe or an invariant; a
// polytope is a region whose edge lies on its rows only, lighter where unbounded, any other set has
// its own plot; band_width fills convex sets along their edge only, edge_overlay adds dashed
// edges on top, zorder moves a call's layers. Raises Error::wrong_value if dims has too few or too
// many or unknown dimensions, the figure has the other dimension (2 or 3), options.set is neither
// "ti" nor "tp", options.step is below 1, or a reachable set lacks the sets or step times needed.
//
// Syntax:
//           plot(fig, S, dims, options);
//           plot(fig, R, dims, options);
//           plot(fig, spec, dims, options);
//           plot(fig, x, dims, options);
//           plot(fig, points, dims, options);
//           plot_over_time(fig, R, dim, options);
//           plot_over_time(fig, x, dim, time_step, options);
//           plot_over_time(fig, T, dim, options);
//           plot_rand_point(fig, S, dims, N, rng, options);
//           plot_rand_point(fig, S, dims, N, options);
//           use_cora_colors(scheme);
//
// Inputs:
//           fig - the figure that receives the layers
//           S - a set
//           R - a reachable set
//           spec - a specification
//           x - trajectories, x[k] the points (N, n) at time k
//           T - trajectories with their times, as simulate returns them
//           points - points (N, n)
//           dims - the one, two or three dimensions to show (0-based)
//           dim - the dimension to show over time (0-based)
//           time_step - the time between two points of x
//           N - the number of random points
//           rng - the generator of the random points
//           options - the look of the plot, see PlotOptions
//           scheme - the color scheme:
//             "CORA:default"        the next color of the default order, filled
//             "CORA:contDynamics"   the blue of a reachable set
//
// Outputs:
//           fig - the figure with the new layers
//
// See also: cora/global/plot/figure.h, cora/global/plot/color.h, cora/global/plot/geometry.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: specification/@specification/plot.m
// CORA: contSet/@taylm/plot.m
// CORA.cpp only: CORA plots through MATLAB figures; this draws into a Figure.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/plot.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/geometry.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "global/plot/private/priv_plot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <source_location>
#include <string>
#include <utility>
#include <vector>


using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The color scheme ----------------------------------------------------------------------------

enum class Scheme { standard, cont_dynamics };

Scheme &aux_scheme() {
    static Scheme scheme = Scheme::standard;
    return scheme;
}

// Outline, fill and opacity of a set: the options, else white for an initial set, else next color.

// The color of a reachable set: the options, else CORA's blue by the scheme, else the next color.
Color aux_reach_color(Figure &fig, const PlotOptions &options) {
    if (options.face_color) {
        return *options.face_color;
    }
    if (options.color) {
        return *options.color;
    }
    if (aux_scheme() == Scheme::cont_dynamics) {
        return cora_color("CORA:reachSet", options.num_colors, options.cidx);
    }
    return fig.next_color();
}


// Arguments ---------------------------------------------------------------------------------------

// The figure must have the dimension (2 or 3) that the plot needs; it takes it if it is empty.
void aux_check_figure(Figure &fig, int dimension) {
    if (fig.dimension != dimension && !fig.layers().empty()) {
        CORA_FAIL(Error::wrong_value, "this figure is " + std::to_string(fig.dimension) +
                                          "-dimensional, but this plot needs " +
                                          std::to_string(dimension) + "; use a figure of its own");
    }
    fig.dimension = dimension;
}

// The dimension is in fewest..most; axes are named unless they are; three make a 3-D figure.
void aux_check_dims(Figure &fig, const PlotDims &dims, std::size_t most = 3,
                    std::size_t fewest = 1) {
    if (dims.size() < fewest || dims.size() > most) {
        CORA_FAIL(Error::wrong_value, "dims must name " + std::to_string(fewest) +
                                          (fewest == most ? "" : " to " + std::to_string(most)) +
                                          " dimensions, e.g. {0, 1}, but " +
                                          std::to_string(dims.size()) + " were given");
    }
    aux_check_figure(fig, dims.size() == 3 ? 3 : 2);
    std::string *labels[3] = {&fig.xlabel, &fig.ylabel, &fig.zlabel};
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (labels[i]->empty()) {
            *labels[i] = "x[" + std::to_string(dims[i]) + "]";
        }
    }
}

// The axes of a plot over time: the time and the dimension.
void aux_time_axes(Figure &fig, int64_t dim) {
    aux_check_figure(fig, 2);
    if (fig.xlabel.empty()) {
        fig.xlabel = "t";
    }
    if (fig.ylabel.empty()) {
        fig.ylabel = "x[" + std::to_string(dim) + "]";
    }
}

/// The vertices (..., p, d) of a set as point lists, d numbers per point: each member split at its
/// NaN rows (the gap between two regions; an empty member has only those), the repeats of a vertex
/// (the padding of a batch) left out.
std::vector<std::vector<double>> aux_members(const Tensor &V) {
    const auto d = static_cast<std::size_t>(V.size(-1)), size = d * std::size_t(V.size(-2));
    const std::vector<double> v = V.data();
    std::vector<std::vector<double>> lists(1);
    for (std::size_t start = 0; size > 0 && start + size <= v.size(); start += size) {
        for (std::size_t r = start; r < start + size; r += d) {
            const auto row = v.begin() + std::ptrdiff_t(r);
            std::vector<double> &rows = lists.back();
            if (std::any_of(row, row + std::ptrdiff_t(d), [](double x) { return std::isnan(x); })) {
                lists.emplace_back(); // a gap: the next region
            } else if (rows.size() < d ||
                       !std::equal(row, row + std::ptrdiff_t(d), rows.end() - std::ptrdiff_t(d))) {
                rows.insert(rows.end(), row, row + std::ptrdiff_t(d));
            }
        }
        lists.emplace_back(); // the next member
    }
    std::erase_if(lists, [](const std::vector<double> &l) { return l.empty(); });
    return lists;
}

/// The outline of a list of points of the plane, in their order: vertices() gives the outline of a
/// planar set counter-clockwise, non-convex where the set is.
Outline aux_outline(const std::vector<double> &rows) {
    Outline out;
    for (std::size_t k = 0; k + 1 < rows.size(); k += 2) {
        out.push_back({rows[k], rows[k + 1]});
    }
    return out;
}

// The outlines of the members of the vertices V (..., p, 2).
std::vector<Outline> aux_vertex_outlines(const Tensor &V) {
    std::vector<Outline> out;
    for (const std::vector<double> &rows : aux_members(V)) {
        out.push_back(aux_outline(rows));
    }
    return out;
}


// The values of a point set (N, n) or of x[k] over time, as the plane points of dims.
std::vector<Point> aux_points(const Tensor &points, const PlotDims &dims,
                              const std::source_location &where = std::source_location::current()) {
    // the points must be a matrix with the dimensions dims
    const std::vector<int64_t> shape = points.shape();
    if (shape.size() != 2) {
        CORA_FAIL_AT(Error::wrong_value,
                     "points must be a matrix (N, n) without batch dimensions, but have " +
                         std::to_string(shape.size()) + " dimensions",
                     where);
    }
    if (dims[0] >= shape[1] || dims[1] >= shape[1] || dims[0] < 0 || dims[1] < 0) {
        CORA_FAIL_AT(Error::wrong_value,
                     "the dimensions " + std::to_string(dims[0]) + " and " +
                         std::to_string(dims[1]) + " do not exist in " + std::to_string(shape[1]) +
                         "-dimensional points",
                     where);
    }
    // the plane point of each row
    const std::vector<double> v = points.data();
    const int64_t N = shape[0], n = shape[1];
    std::vector<Point> out;
    out.reserve(N);
    for (int64_t j = 0; j < N; ++j) {
        out.push_back({v[static_cast<std::size_t>(j * n + dims[0])],
                       v[static_cast<std::size_t>(j * n + dims[1])]});
    }
    return out;
}

// A halfspace {x | a'x <= b} of a polytope, the normal a on the dimensions dims.
struct PlotRow {
    Point normal;
    double b;
};

// The rows of the polytope A x <= b, Ae x = be (an equality as two rows), on the dimensions dims.
std::vector<PlotRow> aux_rows(const Polytope &P, const PlotDims &dims,
                              const std::source_location &where = std::source_location::current()) {
    const Polytope::Constraints C = P.constraints();
    const int64_t n = P.dim();
    if (dims[0] >= n || dims[1] >= n || dims[0] < 0 || dims[1] < 0) {
        CORA_FAIL_AT(Error::wrong_value,
                     "the dimensions " + std::to_string(dims[0]) + " and " +
                         std::to_string(dims[1]) + " do not exist in the halfspace",
                     where);
    }
    std::vector<PlotRow> rows;
    // a matrix with its offsets, times sign, as rows on the two dimensions
    const auto add = [&](const Tensor &A, const Tensor &b, double sign) {
        if (A.numel() == 0) {
            return;
        }
        const std::vector<double> a = A.data(), offsets = b.data();
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            rows.push_back({{sign * a[i * static_cast<std::size_t>(n) + std::size_t(dims[0])],
                             sign * a[i * static_cast<std::size_t>(n) + std::size_t(dims[1])]},
                            sign * offsets[i]});
        }
    };
    add(C.A, C.b, 1.0);
    add(C.Ae, C.be, 1.0);
    add(C.Ae, C.be, -1.0);
    return rows;
}


// Bands -------------------------------------------------------------------------------------------

// Whether a band can hold the polygon: every vertex lies near the boundary of its hull.
bool aux_convex(const Outline &p) {
    if (p.size() < 4) {
        return true;
    }
    const Outline hull = planar_hull(std::vector<Point>(p.begin(), p.end()));
    double extent = 0;
    for (const Point &v : hull) {
        extent = std::max(extent, norm(sub(v, hull[0])));
    }
    return std::all_of(p.begin(), p.end(), [&](const Point &v) {
        for (std::size_t i = 0; i < hull.size(); ++i) {
            if (segment_distance(v, hull[i], hull[(i + 1) % hull.size()]) <=
                numerics::kThinTolerance * extent) {
                return true;
            }
        }
        return false;
    });
}


// Unbounded sets ----------------------------------------------------------------------------------

// The rows of one region of an unbounded set in the plane.
using Rows = std::vector<Figure::Row>;

// Whether x satisfies all rows, up to rounding.
bool aux_holds(const Rows &rows, const Point &x) {
    return std::all_of(rows.begin(), rows.end(), [&](const Figure::Row &r) {
        const double scale = std::abs(r.b) + std::abs(r.a[0] * x[0]) + std::abs(r.a[1] * x[1]);
        return r.a[0] * x[0] + r.a[1] * x[1] - r.b <= numerics::kUnionExtent * (1 + scale);
    });
}

// Points of the set for the limits: its corners, and the points of it closest to the origin.
Outline aux_anchors(const Rows &rows) {
    Outline out;
    const auto add = [&](const Point &x) {
        if (std::isfinite(x[0]) && std::isfinite(x[1]) && aux_holds(rows, x)) {
            out.push_back(x);
        }
    };
    add({0, 0});
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Point &a = rows[i].a;
        const double n = dot(a, a);
        if (n > 0) {
            add({a[0] * rows[i].b / n, a[1] * rows[i].b / n});
        }
        for (std::size_t j = i + 1; j < rows.size(); ++j) {
            const Point &c = rows[j].a;
            const double det = cross(a, c);
            if (std::abs(det) > numerics::kParallelRows * norm(a) * norm(c)) {
                add({(rows[i].b * c[1] - rows[j].b * a[1]) / det,
                     (a[0] * rows[j].b - c[0] * rows[i].b) / det});
            }
        }
    }
    return out;
}

// The rows of a set without area (a line, a ray) are moved apart, so that clipping keeps it.
void aux_widen_flat(Rows &rows) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t j = i + 1; j < rows.size(); ++j) {
            Figure::Row &r = rows[i], &s = rows[j];
            if ((r.a[0] != 0 || r.a[1] != 0) && r.a[0] == -s.a[0] && r.a[1] == -s.a[1] &&
                r.b == -s.b) {
                const double slack = numerics::kPlotEqual * 1e-3 * (1 + std::abs(r.b));
                r.b += slack;
                s.b += slack;
            }
        }
    }
}

// The two rows that keep a set of one dimension on its axis.
void aux_add_axis(Rows &rows) {
    rows.push_back({{0, 1}, 0});
    rows.push_back({{0, -1}, 0});
}

// The rows of a polytope of one or two dimensions, an equality as two rows.
Rows aux_polytope_rows(const Polytope &Q) {
    const Polytope::Constraints C = Q.constraints();
    const auto n = static_cast<std::size_t>(Q.dim());
    Rows rows;
    const auto add = [&](const Tensor &A, const Tensor &b, double sign) {
        if (A.numel() == 0) {
            return;
        }
        const std::vector<double> a = A.data(), offsets = b.data();
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            rows.push_back(
                {{sign * a[i * n], n > 1 ? sign * a[i * n + 1] : 0.0}, sign * offsets[i]});
        }
    };
    add(C.A, C.b, 1.0);
    add(C.Ae, C.be, 1.0);
    add(C.Ae, C.be, -1.0);
    if (n == 1) {
        aux_add_axis(rows);
    }
    return rows;
}

// The regions of an interval whose projection is unbounded, one a member that is not empty.
std::optional<std::vector<Rows>> aux_interval_regions(const Interval &box) {
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    const auto finite = [](double x) { return std::isfinite(x); };
    if (std::all_of(lo.begin(), lo.end(), finite) && std::all_of(hi.begin(), hi.end(), finite)) {
        return std::nullopt;
    }
    // a row per finite bound
    const auto d = static_cast<std::size_t>(box.dim());
    std::vector<Rows> regions;
    for (std::size_t start = 0; start + d <= lo.size(); start += d) {
        Rows rows;
        bool empty = false;
        for (std::size_t i = 0; i < d; ++i) {
            const double l = lo[start + i], u = hi[start + i];
            empty = empty || !(l <= u) || l == INFINITY || u == -INFINITY;
            const Point a = {i == 0 ? 1.0 : 0.0, i == 1 ? 1.0 : 0.0};
            if (std::isfinite(u)) {
                rows.push_back({a, u});
            }
            if (std::isfinite(l)) {
                rows.push_back({{-a[0], -a[1]}, -l});
            }
        }
        if (d == 1) {
            aux_add_axis(rows);
        }
        if (!empty) {
            regions.push_back(std::move(rows));
        }
    }
    return regions;
}

// Refuses a zonotope with entries that are not finite: it has no vertices to draw.
void aux_check_finite(const Zonotope &Z) {
    for (const Tensor &part : {Z.center(), Z.generators()}) {
        const std::vector<double> x = part.data();
        if (!std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); })) {
            CORA_FAIL(Error::not_supported,
                      std::string("plot of a zonotope with entries that are not finite; write an "
                                  "unbounded set as an Interval or a Polytope"));
        }
    }
}

// The regions of a set that is unbounded in dims; nothing for a bounded one, drawn by its vertices.
std::optional<std::vector<Rows>> aux_unbounded(const ContSet &S, const PlotDims &dims) {
    std::optional<std::vector<Rows>> regions;
    // by the projection: a set unbounded in other dimensions only is bounded here
    if (const auto *P = dynamic_cast<const Polytope *>(&S)) {
        if (!P->is_v_rep() && P->constraints().b.ndim() == 1 && !P->is_bounded()) {
            const Polytope Q = P->project(dims);
            if (!Q.is_bounded()) {
                regions = {aux_polytope_rows(Q)};
            }
        }
    } else if (dynamic_cast<const Interval *>(&S) != nullptr) {
        regions = aux_interval_regions(S.project(dims)->interval());
    } else if (dynamic_cast<const Fullspace *>(&S) != nullptr) {
        (void)S.project(dims); // checks the dimensions
        regions = {Rows{}};
        if (dims.size() == 1) {
            aux_add_axis(regions->front());
        }
    } else if (dynamic_cast<const SpectraShadow *>(&S) != nullptr) {
        if (!S.project(dims)->is_bounded()) {
            CORA_FAIL(Error::not_supported,
                      std::string("plot of an unbounded spectrahedral shadow: it has no halfspaces "
                                  "to draw up to the limits; intersect it with a box first"));
        }
    } else if (const auto *Z = dynamic_cast<const Zonotope *>(&S)) {
        aux_check_finite(*Z);
    }
    if (regions && dims.size() == 3) {
        CORA_FAIL(Error::not_supported,
                  std::string("plot of an unbounded set in three dimensions: a surface needs faces "
                              "that end; intersect the set with a box first"));
    }
    return regions;
}

// The regions with the look that the set would have if it were bounded.
void aux_add_unbounded(Figure &fig, std::vector<Rows> regions, const SetColors &colors, bool plane,
                       const PlotOptions &options) {
    for (std::size_t k = 0; k < regions.size(); ++k) {
        aux_widen_flat(regions[k]);
        const Outline anchors = aux_anchors(regions[k]);
        Figure::Layer &layer = fig.add_region(std::move(regions[k]), colors.edge, colors.face,
                                              k == 0 ? options.label : "");
        layer.line_width = options.line_width.value_or(1.0);
        layer.face_alpha = options.filled ? colors.alpha : 0.0;
        layer.zorder = 3;
        layer.anchors = anchors;
        if (plane) {
            layer.band_width = options.band_width;
        }
    }
}


// Sets --------------------------------------------------------------------------------------------

// The polygons of a bounded set in one or two dimensions, checked for the band.
std::vector<Outline> aux_set_polygons(const ContSet &S, const PlotDims &dims,
                                      const PlotOptions &options) {
    if (dims.size() == 3) {
        return {};
    }
    std::vector<Outline> polygons = priv_polygons(S, dims);
    // one dimension has no band
    if (dims.size() == 2) {
        priv_check_band(polygons, options);
    }
    return polygons;
}

// The layer of a bounded set: the faces of its hull in space, else its polygons.
void aux_add_set(Figure &fig, const ContSet &S, std::vector<Outline> polygons, const PlotDims &dims,
                 const SetColors &colors, const PlotOptions &options) {
    const std::optional<Color> fill =
        options.filled ? std::optional<Color>(colors.face) : std::nullopt;
    const double width = options.line_width.value_or(1.0);
    if (dims.size() == 3) {
        fig.add_surface(priv_faces(S, dims), colors.edge, fill, width, options.label).face_alpha =
            colors.alpha;
        return;
    }
    Figure::Layer &layer = fig.add_polygons(std::move(polygons), colors.edge, fill, width,
                                            options.label, options.unify);
    layer.face_alpha = colors.alpha;
    if (dims.size() == 2) {
        layer.band_width = options.band_width;
    }
}


// Reachable sets ----------------------------------------------------------------------------------

// Which sets of R are drawn: "ti" or "tp", every step-th; without time-interval sets, points.
template <class S>
const std::vector<S> &aux_sets(const ReachSet<S> &R, const PlotOptions &options) {
    if (options.set != "ti" && options.set != "tp") {
        CORA_FAIL(Error::wrong_value, "set must be \"ti\" (the time-interval sets) or "
                                      "\"tp\" (the time-point sets), but is \"" +
                                          options.set + "\"");
    }
    if (options.step < 1) {
        CORA_FAIL(Error::wrong_value,
                  "step must be at least 1, but is " + std::to_string(options.step));
    }
    if (options.set == "ti" && R.time_interval.empty()) {
        warn(Warning::fallback,
             "no time-interval reachable set; the time-point reachable set is plotted instead");
        return R.time_point;
    }
    return options.set == "ti" ? R.time_interval : R.time_point;
}

// The range of dimension dim of each set, as (lower, upper) per set and batch member.
template <class S>
std::vector<Point> aux_ranges(const std::vector<S> &sets, int64_t dim) {
    std::vector<Point> ranges;
    for (const S &Z : sets) {
        const ContSet &set = Z;
        const Interval box = set.project({dim})->interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        for (std::size_t b = 0; b < lo.size(); ++b) {
            if (std::isinf(lo[b]) || std::isinf(hi[b])) {
                CORA_FAIL(Error::not_supported,
                          std::string("plot over time of a set that is unbounded"));
            }
            ranges.push_back({lo[b], hi[b]});
        }
    }
    return ranges;
}

// The times 0, step, ..., (count - 1) step.
std::vector<double> aux_multiples(std::size_t count, double step) {
    std::vector<double> times(count);
    for (std::size_t k = 0; k < count; ++k) {
        times[k] = static_cast<double>(k) * step;
    }
    return times;
}

// The count step times: multiples of time_step, else the adaptive times R.time if recorded.
template <class S>
std::vector<double> aux_step_times(const ReachSet<S> &R, std::size_t count) {
    if (R.time_step > 0) {
        return aux_multiples(count, R.time_step);
    }
    if (R.time.size() < count) {
        CORA_FAIL(Error::wrong_value, "the reachable set has neither a time_step "
                                      "nor the step times R.time; the algorithms of reach set "
                                      "them, or set R.time_step");
    }
    return R.time;
}


// Drawing steps -----------------------------------------------------------------------------------

/// The region of a reachable set lies under the sets: zorder 1, opaque unless face_alpha says
/// otherwise; its outline has the color of its fill.
void aux_add_reach_layer(Figure &fig, std::vector<Outline> polygons, const Color &color,
                         bool filled, const PlotOptions &options) {
    const std::optional<Color> fill = filled ? std::optional<Color>(color) : std::nullopt;
    Figure::Layer &layer =
        fig.add_polygons(std::move(polygons), options.edge_color.value_or(color), fill,
                         options.line_width.value_or(1.0), options.label, options.unify);
    layer.zorder = 1;
    layer.face_alpha = options.face_alpha.value_or(1.0);
    layer.band_width = options.band_width;
}

// The faces of every step-th set of a reachable set, drawn as one surface.
template <class S>
void aux_add_reach_faces(Figure &fig, const std::vector<S> &sets, const PlotDims &dims,
                         const Color &color, const PlotOptions &options) {
    std::vector<std::vector<Point3>> faces;
    for (std::size_t k = 0; k < sets.size(); k += static_cast<std::size_t>(options.step)) {
        for (std::vector<Point3> &face : priv_faces(sets[k], dims)) {
            faces.push_back(std::move(face));
        }
    }
    const std::optional<Color> fill = options.filled ? std::optional<Color>(color) : std::nullopt;
    fig.add_surface(std::move(faces), options.edge_color.value_or(color), fill,
                    options.line_width.value_or(1.0), options.label)
        .face_alpha = options.face_alpha.value_or(1.0);
}

// The projected polygons of every step-th set.
template <class S>
std::vector<Outline> aux_outlines(const std::vector<S> &sets, const PlotDims &dims, int64_t step) {
    std::vector<Outline> polygons;
    for (std::size_t k = 0; k < sets.size(); k += static_cast<std::size_t>(step)) {
        const std::vector<Outline> p = priv_polygons(sets[k], dims);
        polygons.insert(polygons.end(), p.begin(), p.end());
    }
    return polygons;
}

// The polygons of the sets of a plane, checked for the band.
template <class S>
std::vector<Outline> aux_checked_outlines(const std::vector<S> &sets, const PlotDims &dims,
                                          const PlotOptions &options) {
    std::vector<Outline> polygons = aux_outlines(sets, dims, options.step);
    priv_check_band(polygons, options);
    return polygons;
}

// The time points of a reachable set, dashed between the reachable set and the sets on top of it.
template <class S>
void aux_add_time_points(Figure &fig, const ReachSet<S> &R, const PlotDims &dims,
                         const PlotOptions &options) {
    if (!options.time_points) {
        return;
    }
    Figure::Layer &layer =
        fig.add_polygons(aux_outlines(R.time_point, dims, options.step),
                         cora_color("CORA:reachSet:dark"), std::nullopt, 0.5, "", false);
    layer.zorder = 2;
    layer.dashed = true;
}

// Over its time interval a set is a rectangle; a time-point set is a vertical line.
template <class S>
std::vector<Outline> aux_time_shapes(const std::vector<S> &sets, int64_t dim,
                                     const std::vector<double> &times, bool intervals,
                                     int64_t step) {
    std::vector<Outline> shapes;
    const std::vector<Point> ranges = aux_ranges(sets, dim);
    const std::size_t batch = sets.empty() ? 1 : ranges.size() / sets.size();
    for (std::size_t i = 0; i < ranges.size(); i += batch * static_cast<std::size_t>(step)) {
        const std::size_t k = i / batch;
        const double t0 = times[k], t1 = intervals ? times[k + 1] : t0;
        for (std::size_t b = 0; b < batch; ++b) {
            const double lo = ranges[i + b][0], hi = ranges[i + b][1];
            if (intervals) {
                shapes.push_back({{t0, lo}, {t1, lo}, {t1, hi}, {t0, hi}});
            } else {
                shapes.push_back(lo == hi ? Outline{{t0, lo}} : Outline{{t0, lo}, {t0, hi}});
            }
        }
    }
    return shapes;
}

// Trajectories need points, and a step to place them on the time axis.
void aux_check_time_step(double time_step) {
    if (!(time_step > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "time_step must be positive, but is " + std::to_string(time_step));
    }
}

// The points of the dimensions dims at each time of a trajectory list.
std::vector<std::vector<Point>>
aux_trajectory(const std::vector<Tensor> &x, const PlotDims &dims,
               const std::source_location &where = std::source_location::current()) {
    if (x.empty()) {
        CORA_FAIL_AT(Error::wrong_value, "no trajectory points given", where);
    }
    std::vector<std::vector<Point>> at;
    at.reserve(x.size());
    for (const Tensor &xk : x) {
        at.push_back(aux_points(xk, dims, where));
    }
    return at;
}

// A trajectory j is the line through its points over time.
std::vector<Outline> aux_lines(const std::vector<std::vector<Point>> &at) {
    std::vector<Outline> lines;
    for (std::size_t j = 0; j < at[0].size(); ++j) {
        Outline line;
        line.reserve(at.size());
        for (const auto &points : at) {
            line.push_back(points[j]);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

// A trajectory j over the time axis: the value of its first coordinate at each of the times.
std::vector<Outline> aux_lines_over_time(const std::vector<std::vector<Point>> &at,
                                         const std::vector<double> &times) {
    std::vector<Outline> lines;
    for (std::size_t j = 0; j < at[0].size(); ++j) {
        Outline line;
        line.reserve(at.size());
        for (std::size_t k = 0; k < at.size(); ++k) {
            line.push_back({times[k], at[k][j][0]});
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

// Only the first line carries the label, so the legend names the trajectories once.
void aux_add_lines(Figure &fig, std::vector<Outline> lines, const PlotOptions &options) {
    const Color color = options.color.value_or(cora_color("CORA:simulations"));
    for (std::size_t j = 0; j < lines.size(); ++j) {
        fig.add_polyline(std::move(lines[j]), color, options.line_width.value_or(0.8),
                         j == 0 ? options.label : "");
    }
}

// The options on all layers of a call: zorder moves them, then edge_overlay copies their edges.
struct NewLayers {
    Figure &fig;
    const PlotOptions &options;
    std::size_t first;
    int exceptions = std::uncaught_exceptions();
    NewLayers(Figure &f, const PlotOptions &o) : fig(f), options(o), first(f.layers().size()) {
        (void)priv_band_width(o); // refused before anything is drawn
    }
    NewLayers(const NewLayers &) = delete;
    NewLayers &operator=(const NewLayers &) = delete;
    ~NewLayers() {
        if (std::uncaught_exceptions() != exceptions) {
            return;
        }
        if (options.zorder) {
            for (std::size_t i = first; i < fig.layers().size(); ++i) {
                fig.layer(i).zorder = *options.zorder;
            }
        }
        if (options.edge_overlay) {
            fig.edge_overlay_layers(first);
        }
    }
};

// How a specification looks: its style name, edge and fill colors (lighter if unbounded).
struct SpecStyle {
    std::string name;
    Color edge, face, face_light;
};

// An unsafe set is red, a safe set and an invariant are green, as CORA colors them.
SpecStyle aux_spec_style(const Specification &spec) {
    switch (spec.type()) {
    case SpecType::safe_set:
    case SpecType::invariant:
        return {"safe", cora_color("CORA:safe"), cora_color("CORA:safe"),
                cora_color("CORA:safeLight")};
    case SpecType::unsafe_set:
        return {"unsafe", cora_color("CORA:unsafe"), cora_color("CORA:unsafe"),
                cora_color("CORA:unsafeLight")};
    default:
        CORA_FAIL(Error::wrong_value, "unknown specification type; expected SafeSet, "
                                      "UnsafeSet or Invariant");
    }
}

// Whether the rows bound the plane: no gap of a half turn between their normals' directions.
bool aux_bounded(const std::vector<PlotRow> &rows) {
    std::vector<double> angles;
    for (const PlotRow &h : rows) {
        if (h.normal[0] != 0 || h.normal[1] != 0) {
            angles.push_back(std::atan2(h.normal[1], h.normal[0]));
        }
    }
    std::sort(angles.begin(), angles.end());
    const double pi = std::acos(-1.0);
    double gap = angles.empty() ? 2 * pi : 2 * pi + angles.front() - angles.back();
    for (std::size_t i = 1; i < angles.size(); ++i) {
        gap = std::max(gap, angles[i] - angles[i - 1]);
    }
    return gap < pi - numerics::kUnionExtent;
}

// The options of the set's own plot for the row of the style: opaque, in the colors of the style.
PlotOptions aux_spec_set_options(const SpecStyle &style, const PlotOptions &options) {
    PlotOptions set_options = options;
    set_options.edge_color = options.edge_color.value_or(options.color.value_or(style.edge));
    set_options.face_color = options.face_color.value_or(options.color.value_or(style.face));
    set_options.color = std::nullopt;
    set_options.face_alpha = 1.0;
    return set_options;
}

// The rows of a polytope as the region of the style: the user's colors win over the style's.
void aux_add_spec_region(Figure &fig, const Polytope &P, const PlotDims &dims,
                         const SpecStyle &style, const PlotOptions &options,
                         const std::source_location &where = std::source_location::current()) {
    std::vector<Figure::Row> rows;
    std::vector<PlotRow> plot_rows = aux_rows(P, dims, where);
    rows.reserve(plot_rows.size());
    for (const PlotRow &h : plot_rows) {
        rows.push_back({h.normal, h.b});
    }
    const bool bounded = aux_bounded(plot_rows);
    const Color face = bounded ? style.face : style.face_light;
    Figure::Layer &region = fig.add_region(
        std::move(rows), options.edge_color.value_or(options.color.value_or(style.edge)),
        options.face_color.value_or(options.color.value_or(face)), options.label, style.name);
    region.line_width = options.line_width.value_or(region.line_width);
    region.band_width = options.band_width;
}

} // namespace


double priv_band_width(const PlotOptions &options) {
    if (!(options.band_width > 0)) {
        CORA_FAIL(Error::wrong_value, "band_width is a fraction of the axes above 0, or infinity, "
                                      "got " +
                                          std::to_string(options.band_width));
    }
    return options.band_width;
}

void priv_check_band(const std::vector<Outline> &polygons, const PlotOptions &options) {
    if (!options.filled || std::isinf(priv_band_width(options))) {
        return;
    }
    const bool united = options.unify && polygons.size() > 1;
    std::vector<Outline> areas;
    for (const Outline &p : polygons) {
        if (p.size() >= 3) {
            areas.push_back(p);
        }
    }
    // the union is what add_polygons draws
    if (united) {
        areas = union_polygons(areas);
    }

    // a clockwise loop of a union is a hole, unless it is a sliver of rounding
    double whole = 0;
    for (const Outline &p : areas) {
        whole += std::abs(area(p));
    }
    // refused at the first hole or dent
    for (const Outline &p : areas) {
        const bool hole = united && area(p) < -numerics::kThinTolerance * whole;
        if (hole || !aux_convex(p)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("band_width needs a convex set, but the polygon drawn is not "
                                  "convex") +
                          (united ? "; with unify=false each set is drawn by itself, with its own "
                                    "band"
                                  : ""));
        }
    }
}

SetColors priv_set_colors(Figure &fig, const PlotOptions &options) {
    // a width that is none is refused before a color is taken
    (void)priv_band_width(options);
    Color edge = cora_color("CORA:simulations"), face = cora_color("CORA:initialSet");
    double alpha = options.face_alpha.value_or(1.0);
    if (options.color || options.face_color || aux_scheme() == Scheme::standard) {
        alpha = options.face_alpha.value_or(0.2);
        const Color base = options.color        ? *options.color
                           : options.face_color ? *options.face_color
                                                : fig.next_color();
        edge = options.color.value_or(options.face_color ? cora_color("CORA:simulations") : base);
        face = options.face_color.value_or(base);
    }
    return {options.edge_color.value_or(edge), face, alpha};
}

/// The outlines of S projected onto dims, per batch member: its vertices in two dimensions, in
/// their order, a bar for one dimension, as in CORA.
std::vector<Outline> priv_polygons(const ContSet &S, const PlotDims &dims) {
    if (dims.size() == 2) {
        std::vector<Outline> out = aux_vertex_outlines(S.project(dims)->vertices());
        for (const Outline &p : out) {
            for (const Point &v : p) {
                if (std::isinf(v[0]) || std::isinf(v[1])) {
                    CORA_FAIL(Error::not_supported,
                              std::string("plot of a set with vertices at infinity"));
                }
            }
        }
        return out;
    }
    const Interval box = S.project(dims)->interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    const std::vector<uint8_t> empty = box.empty_mask().flags(box.batch_shape());
    std::vector<Outline> bars;
    bars.reserve(lo.size());
    for (std::size_t b = 0; b < lo.size(); ++b) {
        if (!empty[b]) {
            bars.push_back(lo[b] == hi[b] ? Outline{{lo[b], 0}} : Outline{{lo[b], 0}, {hi[b], 0}});
        }
    }
    return bars;
}

/// The faces of the convex hulls of the vertices of S projected onto three dimensions, per batch
/// member.
std::vector<std::vector<Point3>> priv_faces(const ContSet &S, const PlotDims &dims) {
    std::vector<std::vector<Point3>> faces;
    for (const std::vector<double> &rows : aux_members(S.project(dims)->vertices())) {
        std::vector<Point3> corners;
        for (std::size_t k = 0; k + 2 < rows.size(); k += 3) {
            corners.push_back({rows[k], rows[k + 1], rows[k + 2]});
        }
        for (std::vector<Point3> &face : hull_faces(corners)) {
            faces.push_back(std::move(face));
        }
    }
    return faces;
}


// ===========================================  MAIN  =========================================== //

// Colors ------------------------------------------------------------------------------------------

void use_cora_colors(const std::string &scheme) {
    // 1. the scheme by its name
    if (scheme == "CORA:default") {
        aux_scheme() = Scheme::standard;
    } else if (scheme == "CORA:contDynamics") {
        aux_scheme() = Scheme::cont_dynamics;
    } else {
        CORA_FAIL(Error::wrong_value, "unknown color scheme '" + scheme +
                                          "'; use \"CORA:default\" or \"CORA:contDynamics\"");
    }
}


// Sets and Reachable Sets -------------------------------------------------------------------------

void plot(Figure &fig, const std::vector<Taylm> &T, const PlotDims &dims,
          const PlotOptions &options) {
    // 1. the polynomial zonotope of the models
    plot(fig, Taylm::poly_zonotope(T), dims, options);
}

void plot(Figure &fig, const ContSet &S, const PlotDims &dims, const PlotOptions &options) {
    // 1. the figure takes the dimensions
    aux_check_dims(fig, dims);
    const NewLayers added(fig, options);
    // 2. a level set has no vertices and is drawn by contours
    if (const auto *L = dynamic_cast<const LevelSet *>(&S)) {
        return priv_add_level_set(fig, *L, dims, priv_set_colors(fig, options), options);
    }
    // 3. an unbounded set is drawn by its rows, else by its polygons in the plane
    std::optional<std::vector<Rows>> regions = aux_unbounded(S, dims);
    std::vector<Outline> polygons =
        regions ? std::vector<Outline>{} : aux_set_polygons(S, dims, options);
    // 4. outline, fill and opacity
    const SetColors colors = priv_set_colors(fig, options);
    // 5. the regions of the unbounded set
    if (regions) {
        return aux_add_unbounded(fig, std::move(*regions), colors, dims.size() == 2, options);
    }
    // 6. faces or polygons
    aux_add_set(fig, S, std::move(polygons), dims, colors, options);
}

template <class S>
void plot(Figure &fig, const ReachSet<S> &R, const PlotDims &dims, const PlotOptions &options) {
    // 1. the figure takes the dimensions
    aux_check_dims(fig, dims, 3, 2);
    const NewLayers added(fig, options);
    // 2. the sets that are drawn
    const std::vector<S> &sets = aux_sets(R, options);
    // 3. 3-D: the faces of the sets, fill and outline in one color
    if (dims.size() == 3) {
        return aux_add_reach_faces(fig, sets, dims, aux_reach_color(fig, options), options);
    }
    // 4. 2-D: the polygons of the sets
    std::vector<Outline> polygons = aux_checked_outlines(sets, dims, options);
    // 5. fill and outline have one color
    const Color color = aux_reach_color(fig, options);
    // 6. the plane is drawn to scale
    fig.equal_axes = true;
    // 7. the region under the sets
    aux_add_reach_layer(fig, std::move(polygons), color, options.filled, options);
    // 8. the time points, if asked for
    aux_add_time_points(fig, R, dims, options);
}

template <class S>
void plot_over_time(Figure &fig, const ReachSet<S> &R, int64_t dim, const PlotOptions &options) {
    // 1. the axes: time and dimension
    aux_time_axes(fig, dim);
    const NewLayers added(fig, options);
    // 2. the sets that are drawn
    const std::vector<S> &sets = aux_sets(R, options);
    // 3. rectangles over time intervals, else lines
    const bool intervals = options.set == "ti" && !R.time_interval.empty();
    // 4. the times of the steps: a set over a step ends where the next begins
    const std::vector<double> times = aux_step_times(R, sets.size() + (intervals ? 1 : 0));
    // 5. the shape of each set over time
    std::vector<Outline> shapes = aux_time_shapes(sets, dim, times, intervals, options.step);
    priv_check_band(intervals ? shapes : std::vector<Outline>{}, options);
    // 6. fill and outline have one color
    const Color color = aux_reach_color(fig, options);
    // 7. rectangles are united into one region; lines are not filled
    aux_add_reach_layer(fig, std::move(shapes), color, options.filled && intervals, options);
}

void plot_over_time(Figure &fig, const std::vector<Tensor> &x, int64_t dim, double time_step,
                    const PlotOptions &options) {
    // 1. the axes: time and dimension
    aux_time_axes(fig, dim);
    const NewLayers added(fig, options);
    // 2. the step places the trajectories on the time axis
    aux_check_time_step(time_step);
    // 3. the values at each time
    const std::vector<std::vector<Point>> at = aux_trajectory(x, {dim, dim});
    // 4. a line per trajectory over time
    aux_add_lines(fig, aux_lines_over_time(at, aux_multiples(at.size(), time_step)), options);
}

void plot_over_time(Figure &fig, const Trajectory &T, int64_t dim, const PlotOptions &options) {
    // 1. the axes: time and dimension
    aux_time_axes(fig, dim);
    const NewLayers added(fig, options);
    // 2. the values at each time point
    const std::vector<std::vector<Point>> at = aux_trajectory(T.points(), {dim, dim});
    // 3. a line per trajectory over its own times
    aux_add_lines(fig, aux_lines_over_time(at, T.t()), options);
}

void plot_rand_point(Figure &fig, const ContSet &S, const PlotDims &dims, int64_t N, Rng &rng,
                     const PlotOptions &options) {
    // 1. draw random points of the set
    plot(fig, S.rand_point(N, rng), dims, options);
}

void plot_rand_point(Figure &fig, const ContSet &S, const PlotDims &dims, int64_t N,
                     const PlotOptions &options) {
    // 1. the points of a fresh generator Rng(kSeed)
    Rng rng(kSeed);
    plot_rand_point(fig, S, dims, N, rng, options);
}


// Specifications and Data -------------------------------------------------------------------------

void plot(Figure &fig, const Specification &spec, const PlotDims &dims,
          const PlotOptions &options) {
    // 1. the figure takes the dimensions
    aux_check_dims(fig, dims, 2, 2);
    // 2. the style of the specification
    const SpecStyle style = aux_spec_style(spec);
    // 3. a polytope is one region: its rows give the edge and the face
    if (spec.set().is<Polytope>()) {
        const NewLayers added(fig, options);
        return aux_add_spec_region(fig, spec.set().as<Polytope>(), dims, style, options);
    }
    // 4. any other set is drawn by its own plot, in the style
    plot(fig, spec.set().get(), dims, aux_spec_set_options(style, options));
}

void plot(Figure &fig, const std::vector<Tensor> &x, const PlotDims &dims,
          const PlotOptions &options) {
    // 1. the figure takes the dimensions
    aux_check_dims(fig, dims);
    const NewLayers added(fig, options);
    // 2. the points at each time, as plane points
    const std::vector<std::vector<Point>> at = aux_trajectory(x, dims);
    // 3. a line per trajectory through its points over time
    aux_add_lines(fig, aux_lines(at), options);
}

void plot(Figure &fig, const Tensor &points, const PlotDims &dims, const PlotOptions &options) {
    // 1. the figure takes the dimensions
    aux_check_dims(fig, dims);
    const NewLayers added(fig, options);
    // 2. points must be a matrix
    if (points.ndim() != 2) {
        CORA_FAIL(Error::wrong_value, "points must be a matrix (N, n) without batch "
                                      "dimensions, but have " +
                                          std::to_string(points.ndim()) + " dimensions");
    }
    // 3. the points as markers
    fig.add_points(aux_points(points, dims), options.color.value_or(cora_color("CORA:simulations")),
                   options.line_width.value_or(2.0), options.label);
}

// The reachable sets of every representation that a system returns.
template void plot(Figure &, const ReachSet<Zonotope> &, const PlotDims &, const PlotOptions &);
template void plot(Figure &, const ReachSet<PolyZonotope> &, const PlotDims &, const PlotOptions &);
template void plot(Figure &, const ReachSet<Set> &, const PlotDims &, const PlotOptions &);
template void plot_over_time(Figure &, const ReachSet<Zonotope> &, int64_t, const PlotOptions &);
template void plot_over_time(Figure &, const ReachSet<PolyZonotope> &, int64_t,
                             const PlotOptions &);
template void plot_over_time(Figure &, const ReachSet<Set> &, int64_t, const PlotOptions &);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
