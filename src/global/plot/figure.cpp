// figure - the layers of one pair of axes and the limits they give
//
// Syntax:
//           figure().add_polygons(...);
//           Figure::Limits l = figure().limits();
//
// Inputs:
//           layers - in the order they are drawn: regions first, then sets, lines, points
//
// Outputs:
//           fig - the layers, the limits and the view of the axes
//
// See also: cora/global/plot/plot.h, src/global/plot/svg.cpp, src/global/plot/tikz.cpp

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: a MATLAB figure's axes, as a value.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/figure.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/geometry.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The range lo..hi widened by 5% on both sides.
void aux_pad(double &lo, double &hi) {
    const double w = hi - lo > numerics::kAxisRange ? hi - lo : std::max(1.0, std::abs(lo) * 0.1);
    lo -= 0.05 * w;
    hi += 0.05 * w;
}

// The limit that the user gave, if any.
void aux_override(const std::optional<std::array<double, 2>> &lim, double &lo, double &hi) {
    if (lim) {
        lo = (*lim)[0];
        hi = (*lim)[1];
    }
}

// Whether two layers look the same in a legend: kind, colors, widths, opacity, dashes.
bool aux_same_look(const Figure::Layer &a, const Figure::Layer &b) {
    return a.kind == b.kind && a.edge.hex() == b.edge.hex() && a.face.hex() == b.face.hex() &&
           a.filled == b.filled && a.face_alpha == b.face_alpha && a.line_width == b.line_width &&
           a.radius == b.radius && a.dashed == b.dashed;
}

// The polygons with an area are united; points and segments have none and stay as they are.
std::vector<Outline> aux_unite(std::vector<Outline> polygons) {
    std::vector<Outline> degenerate; // points and segments have no area to unite
    std::vector<Outline> areas;
    for (Outline &p : polygons) {
        (p.size() < 3 ? degenerate : areas).push_back(std::move(p));
    }
    polygons = union_polygons(areas);
    polygons.insert(polygons.end(), degenerate.begin(), degenerate.end());
    return polygons;
}

// The extent of the polygons and faces of the layers; -1..1 if nothing is drawn yet.
Figure::Limits aux_data_limits(const std::vector<Figure::Layer> &layers) {
    Figure::Limits l{1e300, -1e300, 1e300, -1e300, 1e300, -1e300};
    auto extend = [&](double x, double y, double z) {
        l.x0 = std::min(l.x0, x);
        l.x1 = std::max(l.x1, x);
        l.y0 = std::min(l.y0, y);
        l.y1 = std::max(l.y1, y);
        l.z0 = std::min(l.z0, z);
        l.z1 = std::max(l.z1, z);
    };
    for (const Figure::Layer &layer : layers) {
        for (const Outline &poly : layer.polygons) {
            for (const Point &p : poly) {
                extend(p[0], p[1], 0);
            }
        }
        for (const std::vector<Point3> &face : layer.faces) {
            for (const Point3 &p : face) {
                extend(p[0], p[1], p[2]);
            }
        }
    }
    if (l.x0 > l.x1) {
        l = {-1, 1, -1, 1, -1, 1};
    }
    return l;
}

/// The x and y range widened around its center so that one unit is as long on both axes of a
/// drawing of pw x ph pixels.
Figure::Limits aux_equal_scale(const Figure::Limits &l, double pw, double ph) {
    const double per_pixel_x = (l.x1 - l.x0) / pw, per_pixel_y = (l.y1 - l.y0) / ph;
    const double s = std::max(per_pixel_x, per_pixel_y);
    const double cx = (l.x0 + l.x1) / 2, cy = (l.y0 + l.y1) / 2;
    return {cx - s * pw / 2, cx + s * pw / 2, cy - s * ph / 2, cy + s * ph / 2, l.z0, l.z1};
}

/// The part of the edge p -> q on the shaded side (value >= 0 at p and q): the corner p if it is
/// shaded, and the crossing with the border if the edge changes sides.
void aux_clip_edge(Outline &out, const Point &p, const Point &q, double vp, double vq) {
    if (vp >= 0) {
        out.push_back(p);
    }
    if ((vp >= 0) != (vq >= 0)) {
        const double t = vp / (vp - vq);
        out.push_back({p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])});
    }
}

// The box cut by every row in turn: the set where all rows hold (convex, empty if they clash).
Outline aux_cut_by_rows(const Outline &box, const std::vector<Figure::Row> &rows) {
    Outline set = box;
    for (const Figure::Row &r : rows) {
        set = Figure::clip_region(set, r.a, r.b, -1);
    }
    return set;
}

// Whether both ends of an edge lie on the line of a row: within the tolerance of the box's extent.
bool aux_on_a_row(const Point &p, const Point &q, const std::vector<Figure::Row> &rows,
                  double extent) {
    for (const Figure::Row &r : rows) {
        const double reach = numerics::kUnionExtent * extent * std::hypot(r.a[0], r.a[1]);
        if (reach > 0 && std::abs(r.a[0] * p[0] + r.a[1] * p[1] - r.b) <= reach &&
            std::abs(r.a[0] * q[0] + r.a[1] * q[1] - r.b) <= reach) {
            return true;
        }
    }
    return false;
}

// The corner p, unless it repeats the last one (clipping gives a corner twice).
void aux_push_corner(Outline &piece, const Point &p, double extent) {
    if (piece.empty() || std::hypot(p[0] - piece.back()[0], p[1] - piece.back()[1]) >
                             numerics::kUnionExtent * extent) {
        piece.push_back(p);
    }
}

// The runs of edges of a convex polygon that lie on a row, as open lines or one closed loop.
void aux_edge_pieces(const Outline &set, const std::vector<Figure::Row> &rows, double extent,
                     Figure::RegionShape &shape) {
    const std::size_t m = set.size();
    std::vector<bool> on(m);
    std::size_t start = m; // an edge on a row whose predecessor is not
    for (std::size_t i = 0; i < m; ++i) {
        on[i] = aux_on_a_row(set[i], set[(i + 1) % m], rows, extent);
    }
    for (std::size_t i = 0; i < m && start == m; ++i) {
        start = on[i] && !on[(i + m - 1) % m] ? i : m;
    }
    if (start == m) {
        // all edges lie on rows, or none does
        if (m > 1 && on[0]) {
            shape.loops.push_back(set);
        }
        return;
    }
    // every run begins after an edge that is off the rows: walk once around from the first
    Outline piece;
    for (std::size_t k = 0; k < m; ++k) {
        const std::size_t i = (start + k) % m;
        if (on[i]) {
            aux_push_corner(piece, set[i], extent);
            aux_push_corner(piece, set[(i + 1) % m], extent);
        } else if (!piece.empty()) {
            if (piece.size() >= 2) {
                shape.lines.push_back(piece);
            }
            piece.clear();
        }
    }
}

// Whether the joint legend is shown: wanted, for several cells, and on in one of them.
bool aux_legend_shown(bool wanted, const std::vector<Figure> &cells) {
    return wanted && cells.size() > 1 &&
           std::any_of(cells.begin(), cells.end(), [](const Figure &f) { return f.legend_on; });
}

// The width of the longest legend entry in cm: 1.2 and 0.17 per character (at least 1).
double aux_longest_entry(const std::vector<std::string> &labels) {
    double longest = 1;
    for (const std::string &label : labels) {
        longest = std::max(longest, 1.2 + 0.17 * static_cast<double>(label.size()));
    }
    return longest;
}

// Adds the layer to the entries unless one of its label and look is there; another look is warned.
void aux_join_entry(std::vector<const Figure::Layer *> &entries, std::vector<std::string> &warned,
                    const Figure::Layer *l) {
    const auto same_label = [&](const Figure::Layer *e) { return e->label == l->label; };
    const auto same_look = [&](const Figure::Layer *e) {
        return same_label(e) && aux_same_look(*e, *l);
    };
    if (l->label.empty() || std::any_of(entries.begin(), entries.end(), same_look)) {
        return;
    }
    if (std::any_of(entries.begin(), entries.end(), same_label) &&
        std::find(warned.begin(), warned.end(), l->label) == warned.end()) {
        warned.push_back(l->label);
        warn("CORA:plot", "legend: the label '" + l->label +
                              "' stands for different looks; give them different labels");
    }
    entries.push_back(l);
}

// The entries of all cells: cell by cell, layer by layer in the order they are drawn.
std::vector<const Figure::Layer *> aux_joined_entries(const std::vector<Figure> &cells) {
    std::vector<const Figure::Layer *> entries;
    std::vector<std::string> warned;
    for (const Figure &cell : cells) {
        std::vector<const Figure::Layer *> stacked;
        for (const Figure::Layer &l : cell.layers()) {
            stacked.push_back(&l);
        }
        std::stable_sort(stacked.begin(), stacked.end(),
                         [](const auto *p, const auto *q) { return p->zorder < q->zorder; });
        for (const Figure::Layer *l : stacked) {
            aux_join_entry(entries, warned, l);
        }
    }
    return entries;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Layers ------------------------------------------------------------------------------------------

Figure::Layer &Figure::add_polygons(std::vector<Outline> polygons, Color edge,
                                    std::optional<Color> face, double line_width,
                                    const std::string &label, bool unify) {
    // 1. a union has no inner edges, and its outline is the outline of the whole
    if (unify && polygons.size() > 1) {
        polygons = aux_unite(std::move(polygons));
    }
    // 2. the layer
    Layer l{Kind::polygons, std::move(polygons), {}, edge, face.value_or(edge)};
    // 3. filled if a face color is given
    l.filled = face.has_value();
    // 4. united when drawn, too
    l.unify = unify;
    // 5. the line width
    l.line_width = line_width;
    // 6. the legend entry
    l.label = label;
    // 7. the layer is the last one
    layers_.push_back(std::move(l));
    // 8. result
    return layers_.back();
}

Figure::Layer &Figure::add_surface(std::vector<std::vector<Point3>> faces, Color edge,
                                   std::optional<Color> face, double line_width,
                                   const std::string &label) {
    // 1. a surface needs a 3-D figure
    if (dimension != 3 && !layers_.empty()) {
        CORA_FAIL(Error::wrong_value, "Figure: a surface needs a three-dimensional figure, but "
                                      "this one has two-dimensional layers");
    }
    // 2. the figure is three-dimensional from now on; a later 2-D plot is refused
    dimension = 3;
    // 3. the layer
    Layer l{Kind::surface, {}, std::move(faces), edge, face.value_or(edge)};
    // 4. filled if a face color is given
    l.filled = face.has_value();
    // 5. the line width
    l.line_width = line_width;
    // 6. the legend entry
    l.label = label;
    // 7. the layer is the last one
    layers_.push_back(std::move(l));
    // 8. result
    return layers_.back();
}


// Lines Points and Regions ------------------------------------------------------------------------

// A polyline is a layer with one polygon that is not closed.
Figure::Layer &Figure::add_polyline(std::vector<Point> points, Color color, double line_width,
                                    const std::string &label) {
    // 1. the layer
    Layer l{Kind::polyline, {Outline(points.begin(), points.end())}, {}, color, color};
    // 2. the line width
    l.line_width = line_width;
    // 3. the legend entry
    l.label = label;
    // 4. lines lie on top
    l.zorder = 4;
    // 5. the layer is the last one
    layers_.push_back(std::move(l));
    // 6. result
    return layers_.back();
}

// Points are a layer with one polygon whose vertices are the dots.
Figure::Layer &Figure::add_points(std::vector<Point> points, Color color, double radius,
                                  const std::string &label) {
    // 1. the layer
    Layer l{Kind::points, {Outline(points.begin(), points.end())}, {}, color, color};
    // 2. the size of the dots
    l.radius = radius;
    // 3. the legend entry
    l.label = label;
    // 4. points lie on top
    l.zorder = 4;
    // 5. the layer is the last one
    layers_.push_back(std::move(l));
    // 6. result
    return layers_.back();
}

// A region is the set of its rows, shaded up to the limits of the axes.
Figure::Layer &Figure::add_region(std::vector<Row> rows, Color edge, Color face,
                                  const std::string &label, const std::string &style) {
    // 1. the layer
    Layer l{Kind::region, {}, {}, edge, face};
    // 2. the rows
    l.rows = std::move(rows);
    // 3. the name of its style
    l.style = style;
    // 4. the legend entry
    l.label = label;
    // 5. the width of the edge
    l.line_width = 1.2;
    // 6. regions lie at the bottom
    l.zorder = 0;
    // 7. the layer is the last one
    layers_.push_back(std::move(l));
    // 8. result
    return layers_.back();
}

// The palette of CORA repeats after its seventh color.
Color Figure::next_color() {
    // 1. the next color of the palette
    return cora_color("CORA:next", 1, ++colors_given_);
}

std::vector<Figure::Layer> Figure::take_layers() {
    // 1. the layers, leaving the figure without
    return std::exchange(layers_, {});
}

// The part of the polygon where sign * (a.x - b) >= 0, cut edge by edge.
Outline Figure::clip_region(const Outline &poly, Point a, double b, double sign) {
    // 1. how far a point lies on the shaded side
    auto value = [&](const Point &p) { return sign * (a[0] * p[0] + a[1] * p[1] - b); };
    // 2. the part
    Outline out;
    // 3. keep the corners on the shaded side, and the crossings of the edges with its border
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const Point &p = poly[i], &q = poly[(i + 1) % poly.size()];
        aux_clip_edge(out, p, q, value(p), value(q));
    }
    // 4. result
    return out;
}

// The set of the rows in the box is the face (or its outside); the edge is where it lies on a row.
Figure::RegionShape Figure::region_shape(const Layer &region, double x0, double x1, double y0,
                                         double y1) {
    // 1. the box
    const Outline box = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    // 2. the set of the rows in the box
    const Outline set = aux_cut_by_rows(box, region.rows);
    // 3. the shape
    RegionShape shape;
    // 4. the face: the set, if it has an area
    if (set.size() >= 3) {
        shape.faces.push_back(set);
    }
    // 5. the edge lies on the rows
    aux_edge_pieces(set, region.rows, std::max(x1 - x0, y1 - y0), shape);
    // 6. result
    return shape;
}

void Figure::clear() {
    // 1. a new figure
    *this = Figure();
}

Figure &figure() {
    // 1. the one current figure
    static Figure current;
    // 2. result
    return current;
}


// Limits and View ---------------------------------------------------------------------------------

// The data limits with a margin; with equal axes, widened so that one unit is as long on both.
Figure::Limits Figure::limits(double pw, double ph) const {
    // 1. the limits of the data, or of an empty picture
    Limits l = aux_data_limits(layers_);
    // 2. the margin of x
    aux_pad(l.x0, l.x1);
    // 3. the margin of y
    aux_pad(l.y0, l.y1);
    // 4. the margin of z
    aux_pad(l.z0, l.z1);
    // 5. equal axes: one unit as long on both
    if (equal_axes && dimension == 2 && pw > 0 && ph > 0) {
        l = aux_equal_scale(l, pw, ph);
    }
    // 6. the limit of x that the user gave
    aux_override(xlim, l.x0, l.x1);
    // 7. the limit of y that the user gave
    aux_override(ylim, l.y0, l.y1);
    // 8. the limit of z that the user gave
    aux_override(zlim, l.z0, l.z1);
    // 9. result
    return l;
}

// The orthographic view of MATLAB's view(azimuth, elevation); azimuth is counter-clockwise from -y.
Point Figure::view(const Point3 &p, double *depth) const {
    // 1. pi
    const double pi = std::acos(-1.0);
    // 2. the angles of the view
    const double a = (azimuth - 90) * pi / 180, e = elevation * pi / 180;
    // 3. the distance along the line of sight
    if (depth) {
        *depth = (p[0] * std::cos(a) + p[1] * std::sin(a)) * std::cos(e) + p[2] * std::sin(e);
    }
    // 4. the point on the screen
    return {-p[0] * std::sin(a) + p[1] * std::cos(a),
            -(p[0] * std::cos(a) + p[1] * std::sin(a)) * std::sin(e) + p[2] * std::cos(e)};
}


// The Grid ----------------------------------------------------------------------------------------

FigureGrid::FigureGrid(int rows, int cols) : rows_(rows), cols_(cols) {
    // 1. a grid needs a cell
    if (rows < 1 || cols < 1) {
        CORA_FAIL(Error::wrong_value, "FigureGrid: needs at least one row and one column, got " +
                                          std::to_string(rows) + " x " + std::to_string(cols));
    }
    // 2. the cells
    cells_.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
}


// The Joint Legend --------------------------------------------------------------------------------

// The labelled layers of all cells, in the order of their first appearance, one per look.
std::vector<const Figure::Layer *> FigureGrid::joint_legend_layers() const {
    // 1. the entries of all cells, if the legend is shown
    return aux_legend_shown(joint_legend, cells_) ? aux_joined_entries(cells_)
                                                  : std::vector<const Figure::Layer *>{};
}

int FigureGrid::legend_columns(const std::vector<std::string> &labels, double width_cm) {
    // 1. the width of the longest entry
    const double longest = aux_longest_entry(labels);
    // 2. as many columns as fit, at most 4 and at most one per entry
    const int fit = static_cast<int>(width_cm / longest);
    return std::clamp(fit, 1, std::max(1, std::min(4, static_cast<int>(labels.size()))));
}

const Figure &FigureGrid::at(int row, int col) const {
    // 1. the cell must exist
    if (row < 0 || row >= rows_ || col < 0 || col >= cols_) {
        CORA_FAIL(Error::wrong_value, "FigureGrid: the cell (" + std::to_string(row) + ", " +
                                          std::to_string(col) + ") does not exist in " +
                                          std::to_string(rows_) + " x " + std::to_string(cols_));
    }
    // 2. the cell, row by row
    return cells_[static_cast<std::size_t>(row) * static_cast<std::size_t>(cols_) +
                  static_cast<std::size_t>(col)];
}

Figure &FigureGrid::at(int row, int col) {
    // 1. the cell, as the constant one
    return const_cast<Figure &>(static_cast<const FigureGrid &>(*this).at(row, col));
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
