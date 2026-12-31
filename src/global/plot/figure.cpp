// figure - the layers of one pair of axes and the limits they give
//
// Syntax:
//           figure().add_polygons(...);
//           Figure::Limits l = figure().limits();
//
// Inputs:
//           layers - in the order they are drawn: regions first, then sets, lines, points,
//             and the edges that are on top
//
// Outputs:
//           fig - the layers, the limits and the view of the axes
//
// See also: cora/global/plot/plot.h, src/global/plot/svg.cpp, src/global/plot/tikz.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: a MATLAB figure's axes, as a value.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/figure.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/geometry.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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

// The extent of the polygons and faces, else around unbounded sets; -1..1 if nothing is drawn.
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
    // nothing but unbounded sets: their anchors, with room around them
    if (l.x0 > l.x1) {
        for (const Figure::Layer &layer : layers) {
            for (const Point &p : layer.anchors) {
                extend(p[0], p[1], 0);
            }
        }
        if (l.x0 <= l.x1) {
            const double room = std::max(1.0, 0.25 * std::max(l.x1 - l.x0, l.y1 - l.y0));
            return {l.x0 - room, l.x1 + room, l.y0 - room, l.y1 + room, -1, 1};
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

// The part of the face farther than the band from all edges, clockwise as a hole; may be empty.
Outline aux_inside_the_band(const Outline &box, const Outline &face,
                            const std::vector<Figure::Row> &rows, double band,
                            const std::array<double, 2> &widths) {
    const double wx = widths[0], wy = widths[1];
    const double extent = std::max(wx, wy), dx = band * wx, dy = band * wy;
    // an edge just outside the box has its band in it, too: look for edges in a wider box
    const Outline set = aux_cut_by_rows({{box[0][0] - dx, box[0][1] - dy},
                                         {box[1][0] + dx, box[1][1] - dy},
                                         {box[2][0] + dx, box[2][1] + dy},
                                         {box[3][0] - dx, box[3][1] + dy}},
                                        rows);
    Outline inner = face;
    // only a row with an edge has a band; its width is a fraction of the box along the row's normal
    for (const Figure::Row &r : rows) {
        bool has_edge = false;
        for (std::size_t i = 0; i < set.size() && !has_edge; ++i) {
            const Point &p = set[i], &q = set[(i + 1) % set.size()];
            has_edge = std::hypot(p[0] - q[0], p[1] - q[1]) > numerics::kUnionExtent * extent &&
                       aux_on_a_row(p, q, {r}, extent);
        }
        if (has_edge) {
            const double reach = band * std::hypot(r.a[0] * wx, r.a[1] * wy);
            inner = Figure::clip_region(inner, r.a, r.b - reach, -1);
        }
    }
    std::reverse(inner.begin(), inner.end());
    return inner;
}

// Whether both ends of an edge lie on one side of the box {x0, x1, y0, y1}.
bool aux_on_the_cut(const Point &p, const Point &q, const std::array<double, 4> &cut) {
    for (std::size_t side = 0; side < 4; ++side) {
        const std::size_t axis = side / 2;
        const double reach = numerics::kUnionExtent * (cut[2 * axis + 1] - cut[2 * axis]);
        if (std::abs(p[axis] - cut[side]) <= reach && std::abs(q[axis] - cut[side]) <= reach) {
            return true;
        }
    }
    return false;
}

// The part of a convex polygon farther than the band from its edges, clockwise; may be empty.
Outline aux_polygon_hole(const Outline &polygon, const Figure::Layer &layer,
                         const std::array<double, 2> &widths) {
    // the hull has no edge that rounding turned the wrong way
    const Outline hull = planar_hull(std::vector<Point>(polygon.begin(), polygon.end()));
    Outline inner = hull;
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const Point &p = hull[i], &q = hull[(i + 1) % hull.size()];
        const Point a = {q[1] - p[1], p[0] - q[0]}; // outward, the hull running counter-clockwise
        if ((a[0] == 0 && a[1] == 0) || (layer.cut && aux_on_the_cut(p, q, *layer.cut))) {
            continue;
        }
        const double reach = layer.band_width * std::hypot(a[0] * widths[0], a[1] * widths[1]);
        inner = Figure::clip_region(inner, a, dot(a, p) - reach, -1);
    }
    std::reverse(inner.begin(), inner.end());
    return inner;
}

// Filled polygons with a band: each without its inner part, and their outlines.
Figure::RegionShape aux_banded_polygons(const Figure::Layer &layer,
                                        const std::array<double, 2> &widths) {
    Figure::RegionShape shape;
    for (const Outline &polygon : layer.polygons) {
        if (polygon.size() < 3) {
            shape.lines.push_back(polygon);
            continue;
        }
        shape.loops.push_back(polygon);
        // faces run counter-clockwise, holes clockwise, so that overlapping bands stay filled
        Outline face = polygon;
        if (area(face) < 0) {
            std::reverse(face.begin(), face.end());
        }
        const Outline hole = aux_polygon_hole(face, layer, widths);
        shape.faces.push_back(std::move(face));
        if (hole.size() >= 3 && area(hole) < 0) {
            shape.faces.push_back(hole);
        }
    }
    return shape;
}

// The face of the set of the rows in the box, if it has an area, with the band.
void aux_add_face(const Outline &box, const Outline &set, const Figure::Layer &region,
                  const std::array<double, 2> &widths, Figure::RegionShape &shape) {
    if (set.size() < 3) {
        return;
    }
    shape.faces.push_back(set);
    // with a band, what lies farther inside is a hole
    const Outline hole =
        std::isinf(region.band_width)
            ? Outline{}
            : aux_inside_the_band(box, set, region.rows, region.band_width, widths);
    if (hole.size() >= 3) {
        shape.faces.push_back(hole);
    }
}


// Zoom lines --------------------------------------------------------------------------------------

// Whether the segment p -> q runs through the inside of the box {x0, y0, x1, y1}.
bool aux_cuts_box(const Point &p, const Point &q, const std::array<double, 4> &box) {
    // 49 points inside the segment, none strictly inside the box
    const double eps = numerics::kUnionExtent;
    for (int i = 1; i < 50; ++i) {
        const double t = i / 50.0, x = p[0] + t * (q[0] - p[0]), y = p[1] + t * (q[1] - p[1]);
        if (x > box[0] + eps && x < box[2] - eps && y > box[1] + eps && y < box[3] - eps) {
            return true;
        }
    }
    return false;
}

// The side of the line a -> b that c lies on: positive left, negative right.
double aux_side(const Point &a, const Point &b, const Point &c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

// Whether the segments p -> q and r -> s cross each other (a common end point does not count).
bool aux_cross(const Point &p, const Point &q, const Point &r, const Point &s) {
    return aux_side(p, q, r) * aux_side(p, q, s) < 0 && aux_side(r, s, p) * aux_side(r, s, q) < 0;
}

// The two shortest non-crossing lines between corners of the region and the inset, outside both.
std::vector<std::array<int, 2>> aux_zoom_links(const std::array<double, 4> &rect,
                                               const std::array<double, 4> &inset) {
    // the lines that run outside both boxes
    std::vector<std::array<int, 2>> valid;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const Point p = Figure::box_corner(rect, a), q = Figure::box_corner(inset, b);
            if (!aux_cuts_box(p, q, rect) && !aux_cuts_box(p, q, inset)) {
                valid.push_back({a, b});
            }
        }
    }
    // the pair of lines with distinct ends that does not cross and is shortest
    auto length = [&](const std::array<int, 2> &l) {
        const Point p = Figure::box_corner(rect, l[0]), q = Figure::box_corner(inset, l[1]);
        return std::hypot(p[0] - q[0], p[1] - q[1]);
    };
    std::vector<std::array<int, 2>> best;
    double shortest = 1e300;
    for (std::size_t i = 0; i < valid.size(); ++i) {
        for (std::size_t j = i + 1; j < valid.size(); ++j) {
            const auto &l = valid[i], &m = valid[j];
            const Point p = Figure::box_corner(rect, l[0]), q = Figure::box_corner(inset, l[1]),
                        r = Figure::box_corner(rect, m[0]), s = Figure::box_corner(inset, m[1]);
            const double total = length(l) + length(m);
            if (l[0] != m[0] && l[1] != m[1] && !aux_cross(p, q, r, s) && total < shortest) {
                shortest = total;
                best = {l, m};
            }
        }
    }
    return best;
}

// The inset in fractions of the axes: the box asked for, or its size in the corner.
std::array<double, 4> aux_zoom_inset(const Figure::Zoom &z,
                                     const std::vector<Figure::Layer> &layers,
                                     const Figure::Limits &lim) {
    if (z.box) {
        return *z.box;
    }
    const double margin = 0.04, w = z.size[0], h = z.size[1];
    int corner = 0; // 0 upper right, 1 upper left, 2 lower left, 3 lower right
    if (z.at == Corner::best) {
        std::vector<std::vector<Outline>> polygons;
        polygons.reserve(layers.size());
        for (const Figure::Layer &l : layers) {
            polygons.push_back(l.polygons);
        }
        corner = legend_corner(unit_boxes(polygons, lim.x0, lim.x1, lim.y0, lim.y1), w + 2 * margin,
                               h + 2 * margin);
    } else {
        corner = z.at == Corner::upper_right  ? 0
                 : z.at == Corner::upper_left ? 1
                 : z.at == Corner::lower_left ? 2
                                              : 3;
    }
    const double x0 = corner == 0 || corner == 3 ? 1 - margin - w : margin;
    const double y0 = corner <= 1 ? 1 - margin - h : margin;
    return {x0, y0, x0 + w, y0 + h};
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
        warn(Warning::ambiguous_label,
             "the label '" + l->label + "' stands for different looks; give them different labels");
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

// The dashed edge copies, on top, of the polygon layers and regions from `first` on.
std::vector<Figure::Layer> aux_edge_copies(const std::vector<Figure::Layer> &layers,
                                           std::size_t first) {
    std::vector<Figure::Layer> copies;
    for (std::size_t i = first; i < layers.size(); ++i) {
        // 1. polygon layers and regions have an edge
        const Figure::Kind kind = layers[i].kind;
        if ((kind != Figure::Kind::polygons && kind != Figure::Kind::region) || layers[i].dashed) {
            continue;
        }
        // 2. the copy: the same polygons or rows, the same edge color and width
        Figure::Layer e = layers[i];
        e.kind = kind == Figure::Kind::region ? Figure::Kind::region_edge : Figure::Kind::polygons;
        e.filled = false;
        e.dashed = true;
        e.label = "";
        e.zorder = 5;
        copies.push_back(std::move(e));
    }
    return copies;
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
        CORA_FAIL(Error::wrong_value, "a surface needs a three-dimensional figure, but "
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

void Figure::edge_overlay_layers(std::size_t first) {
    // 1. the copies of the edges, one per layer that has an edge to copy
    std::vector<Layer> copies = aux_edge_copies(layers_, first);
    // 2. above all other layers
    layers_.insert(layers_.end(), std::make_move_iterator(copies.begin()),
                   std::make_move_iterator(copies.end()));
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
    // 1. the box, and the widths that a band is a fraction of
    const Outline box = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    const std::array<double, 2> widths =
        region.band_box.value_or(std::array<double, 2>{x1 - x0, y1 - y0});
    // 2. polygons keep their outlines, and have faces of their own
    if (region.kind == Kind::polygons) {
        return aux_banded_polygons(region, widths);
    }
    // 3. the set of the rows in the box
    const Outline set = aux_cut_by_rows(box, region.rows);
    // 4. the shape
    RegionShape shape;
    // 5. the face
    aux_add_face(box, set, region, widths, shape);
    // 6. the edge lies on the rows
    aux_edge_pieces(set, region.rows, std::max(x1 - x0, y1 - y0), shape);
    // 7. result
    return shape;
}


// Zoom --------------------------------------------------------------------------------------------

// The zoom of a figure of two dimensions with a region that has an extent.
void Figure::zoom(const Zoom &z) {
    // 1. only axes of two dimensions can be zoomed
    if (dimension == 3) {
        CORA_FAIL(Error::wrong_value, "a three-dimensional figure cannot be zoomed");
    }
    // 2. the region has an extent
    if (!(z.x[0] < z.x[1]) || !(z.y[0] < z.y[1])) {
        CORA_FAIL(Error::wrong_value,
                  "the limits x and y of the region must each be (lower, upper) "
                  "with lower < upper");
    }
    // 3. the size is a fraction of the axes
    if (!(z.size[0] > 0 && z.size[0] <= 1 && z.size[1] > 0 && z.size[1] <= 1)) {
        CORA_FAIL(Error::wrong_value, "size is the width and height of the inset in "
                                      "fractions of the axes, each in (0, 1]");
    }
    // 4. a box has an extent
    if (z.box && !((*z.box)[0] < (*z.box)[2] && (*z.box)[1] < (*z.box)[3])) {
        CORA_FAIL(Error::wrong_value, "box is {x0, y0, x1, y1} with x0 < x1 and "
                                      "y0 < y1, in fractions of the axes");
    }
    // 5. the zoom
    zoom_ = z;
}

Point Figure::box_corner(const std::array<double, 4> &box, int corner) {
    // 1. lower left, lower right, upper right, upper left
    return {corner == 1 || corner == 2 ? box[2] : box[0], corner >= 2 ? box[3] : box[1]};
}

Figure::ZoomLayout Figure::zoom_layout(const Limits &lim) const {
    // 1. only a zoomed figure has one
    if (!zoom_) {
        CORA_FAIL(Error::wrong_value, "the figure is not zoomed");
    }
    // 2. the region in fractions of the axes
    const double wx = lim.x1 - lim.x0, wy = lim.y1 - lim.y0;
    const std::array<double, 4> rect = {(zoom_->x[0] - lim.x0) / wx, (zoom_->y[0] - lim.y0) / wy,
                                        (zoom_->x[1] - lim.x0) / wx, (zoom_->y[1] - lim.y0) / wy};
    // 3. the inset, and the lines from the region to it
    const std::array<double, 4> inset = aux_zoom_inset(*zoom_, layers_, lim);
    // 4. result
    return {rect, inset, aux_zoom_links(rect, inset)};
}

std::vector<Outline> Figure::zoom_area(const Limits &lim) const {
    // 1. nothing without a zoom
    if (!zoom_) {
        return {};
    }
    // 2. the inset in data coordinates
    const std::array<double, 4> a = zoom_layout(lim).inset;
    const double x0 = lim.x0 + a[0] * (lim.x1 - lim.x0), x1 = lim.x0 + a[2] * (lim.x1 - lim.x0);
    const double y0 = lim.y0 + a[1] * (lim.y1 - lim.y0), y1 = lim.y0 + a[3] * (lim.y1 - lim.y0);
    // 3. result
    return {{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}};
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
        CORA_FAIL(Error::wrong_value, "needs at least one row and one column, got " +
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
        CORA_FAIL(Error::wrong_value, "the cell (" + std::to_string(row) + ", " +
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
