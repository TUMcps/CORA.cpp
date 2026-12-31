// band - the fill of polygons reduced to a band along their border
//
// The band is the set without its inner part: the points farther than the band from the border, in
// fractions of the widths x and y. A convex polygon loses its inner polygon, cut row by row. For
// any other set, and for several loops of a union, convex pieces cover the border (a strip inwards
// per edge, a sector per reflex corner); the holes of their union inside the set are the inner
// part.
//
// Syntax:
//           Figure::RegionShape shape = priv_banded_polygons(layer, widths);
//
// Inputs:
//           layer - filled polygons with a finite band_width; with unify the loops of one set
//             (holes clockwise), else each polygon a set of its own
//           widths - the widths {x, y} that the band is a fraction of
//
// Outputs:
//           shape - faces (outer boundaries counter-clockwise, holes clockwise), the outlines as
//             loops and lines
//
// See also: Figure::region_shape, union_polygons

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA fills its sets whole.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/tensor/tolerance.h"
#include "global/plot/private/priv_plot.h"
#include "global/private/priv_polygon_union.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The loops of one set: outer boundaries counter-clockwise, holes clockwise.
using Loops = std::vector<Outline>;

// The part of the sides of a box that an edge lies on: per axis -1 (low), 1 (high) or 0.
Point aux_cut_side(const Point &p, const Point &q, const std::array<double, 4> &cut) {
    Point out = {0, 0};
    for (std::size_t side = 0; side < 4; ++side) {
        const std::size_t axis = side / 2;
        const double reach = numerics::kUnionExtent * (cut[2 * axis + 1] - cut[2 * axis]);
        if (std::abs(p[axis] - cut[side]) <= reach && std::abs(q[axis] - cut[side]) <= reach) {
            out[axis] = side % 2 == 0 ? -1.0 : 1.0;
        }
    }
    return out;
}


// Convex sets -------------------------------------------------------------------------------------

// Whether a band can be cut row by row: every vertex lies near the boundary of the hull.
bool aux_convex(const Outline &p, const Outline &hull) {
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

// The part of a convex polygon farther than the band from its edges, clockwise; may be empty.
Outline aux_convex_hole(const Outline &hull, const Figure::Layer &layer,
                        const std::array<double, 2> &widths) {
    Outline inner = hull;
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const Point &p = hull[i], &q = hull[(i + 1) % hull.size()];
        const Point a = {q[1] - p[1], p[0] - q[0]}; // outward, the hull running counter-clockwise
        const bool cut = layer.cut && aux_cut_side(p, q, *layer.cut) != Point{0, 0};
        if ((a[0] == 0 && a[1] == 0) || cut) {
            continue;
        }
        const double reach = layer.band_width * std::hypot(a[0] * widths[0], a[1] * widths[1]);
        inner = Figure::clip_region(inner, a, dot(a, p) - reach, -1);
    }
    std::reverse(inner.begin(), inner.end());
    return inner;
}


// Pieces along the border -------------------------------------------------------------------------

// The border moved away where it was cut off at a box, so that no band follows the cut.
Outline aux_push_out(const Outline &loop, const std::array<double, 4> &cut, double far) {
    Outline out;
    const std::size_t n = loop.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Point &v = loop[i];
        const Point before = aux_cut_side(loop[(i + n - 1) % n], v, cut),
                    after = aux_cut_side(v, loop[(i + 1) % n], cut);
        const bool b = before != Point{0, 0}, a = after != Point{0, 0};
        const Point moved = {v[0] + far * std::clamp(before[0] + after[0], -1.0, 1.0),
                             v[1] + far * std::clamp(before[1] + after[1], -1.0, 1.0)};
        // between two cut edges the corner moves; at the end of the cut it stays and moves
        if (a && !b) {
            out.push_back(v);
        }
        out.push_back(moved);
        if (b && !a) {
            out.push_back(v);
        }
    }
    return out;
}

// The sector at v of radius r, counter-clockwise from the direction `from` by `angle` <= pi.
Outline aux_sector(const Point &v, const Point &from, double angle, double r) {
    const double step = std::acos(-1.0) / 16, start = std::atan2(from[1], from[0]);
    const int parts = std::max(1, static_cast<int>(std::ceil(angle / step)));
    Outline out = {v};
    for (int k = 0; k <= parts; ++k) {
        const double t = start + angle * k / parts;
        out.push_back({v[0] + r * std::cos(t), v[1] + r * std::sin(t)});
    }
    return out;
}

// The convex pieces that cover the points within r of the loop, inside the set.
void aux_add_pieces(const Outline &loop, double r, std::vector<Outline> &pieces) {
    // a little outwards too, so that the pieces overlap and hole vertices lie off the border
    const double out = r / 4;
    const std::size_t n = loop.size();
    const auto normal = [&](std::size_t i) { // unit, to the left: into the set
        const Point d = sub(loop[(i + 1) % n], loop[i]);
        const double len = norm(d);
        return Point{-d[1] / len, d[0] / len};
    };
    for (std::size_t i = 0; i < n; ++i) {
        const Point &p = loop[i], &q = loop[(i + 1) % n];
        const Point m = normal(i);
        const auto at = [&](const Point &v, double s) {
            return Point{v[0] + s * m[0], v[1] + s * m[1]};
        };
        pieces.push_back({at(p, -out), at(q, -out), at(q, r), at(p, r)});
        // the corner at q: a gap between the strips on the inner side (reflex) or the outer one
        const Point next = normal((i + 1) % n);
        const double turn = std::atan2(cross(m, next), dot(m, next));
        if (turn < 0) {
            pieces.push_back(aux_sector(q, next, -turn, r));
        } else if (turn > 0) {
            pieces.push_back(aux_sector(q, {-m[0], -m[1]}, turn, out));
        }
    }
}

// Whether x lies inside an odd number of the loops.
bool aux_inside(const Point &x, const Loops &loops) {
    bool in = false;
    for (const Outline &l : loops) {
        for (std::size_t i = 0, j = l.size() - 1; i < l.size(); j = i++) {
            if ((l[i][1] > x[1]) != (l[j][1] > x[1]) &&
                x[0] < l[j][0] + (l[i][0] - l[j][0]) * (x[1] - l[j][1]) / (l[i][1] - l[j][1])) {
                in = !in;
            }
        }
    }
    return in;
}

// The union of the pieces around the border; with a width a little off if the loops stay open.
Loops aux_border_union(const Loops &border, double r) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::vector<Outline> pieces;
        for (const Outline &loop : border) {
            aux_add_pieces(loop, r + attempt * numerics::kPlotResolution / 10, pieces);
        }
        if (std::optional<Loops> loops = union_closed_loops(pieces)) {
            return *loops;
        }
    }
    CORA_FAIL(Error::report_to_dev,
              std::string("the band of a non-convex set could not be computed"));
}

// The holes and islands that make the inner part of the set, in units of the widths.
Loops aux_inner_part(const Loops &set, const Figure::Layer &layer) {
    // 1. the border: corners the picture cannot show dropped, cut edges moved away
    Loops border;
    const double r = layer.band_width;
    for (const Outline &loop : set) {
        Outline l = thin_polygon(loop, {numerics::kPlotResolution, numerics::kPlotResolution});
        if (l.size() >= 3) {
            border.push_back(std::move(l));
        }
    }
    if (layer.cut) {
        // the layer's cut is given in units of the widths here
        for (Outline &loop : border) {
            loop = aux_push_out(loop, *layer.cut, 3 * r);
        }
    }
    // 2. the holes of the union of the pieces that lie in the set
    const Loops around = aux_border_union(border, r);
    Loops holes, inner;
    for (const Outline &l : around) {
        if (area(l) < 0 && aux_inside(l[0], border)) {
            holes.push_back(l);
        }
    }
    // 3. and the islands of the union within them
    for (const Outline &l : around) {
        if (area(l) > 0 && aux_inside(l[0], border) && aux_inside(l[0], holes)) {
            inner.push_back(l);
        }
    }
    inner.insert(inner.end(), holes.begin(), holes.end());
    return inner;
}


// Sets --------------------------------------------------------------------------------------------

// The box {x0, x1, y0, y1} cut out of a loop.
Outline aux_clip_box(Outline loop, const std::array<double, 4> &box) {
    loop = Figure::clip_region(loop, {1, 0}, box[0], 1);
    loop = Figure::clip_region(loop, {1, 0}, box[1], -1);
    loop = Figure::clip_region(loop, {0, 1}, box[2], 1);
    return Figure::clip_region(loop, {0, 1}, box[3], -1);
}

// The loops in other units: each coordinate times its factor.
Loops aux_scaled(const Loops &loops, const Point &factor) {
    Loops out = loops;
    for (Outline &l : out) {
        for (Point &v : l) {
            v = {v[0] * factor[0], v[1] * factor[1]};
        }
    }
    return out;
}

// Loops that cross themselves or each other, as the border of the points that they wind around.
Loops aux_uncrossed(const Loops &set, const std::array<double, 2> &widths) {
    Loops units = aux_scaled(set, {1 / widths[0], 1 / widths[1]});
    for (Outline &l : units) {
        l = thin_polygon(l, {numerics::kPlotResolution, numerics::kPlotResolution});
    }
    const std::optional<Loops> wound = nonzero_loops(units);
    if (!wound) {
        CORA_FAIL(Error::wrong_value, std::string("band_width needs outlines that do not cross: "
                                                  "their union could not be computed"));
    }
    return *wound == units ? set : aux_scaled(*wound, {widths[0], widths[1]});
}

// The faces of one set: its loops and, with opposite winding, its inner part.
void aux_add_set_faces(const Loops &given, const Figure::Layer &layer,
                       const std::array<double, 2> &widths, std::vector<Outline> &faces) {
    const Loops set = aux_uncrossed(given, widths);
    faces.insert(faces.end(), set.begin(), set.end());
    // a single convex loop is cut row by row, exactly
    if (set.size() == 1) {
        const Outline hull = planar_hull(std::vector<Point>(set[0].begin(), set[0].end()));
        if (aux_convex(set[0], hull)) {
            Outline hole = aux_convex_hole(hull, layer, widths);
            if (hole.size() >= 3 && area(hole) < 0) {
                faces.push_back(std::move(hole));
            }
            return;
        }
    }
    // else in units of the widths, where the band has one width all around
    Figure::Layer unit = layer;
    if (unit.cut) {
        const std::array<double, 4> &c = *layer.cut;
        unit.cut = {c[0] / widths[0], c[1] / widths[0], c[2] / widths[1], c[3] / widths[1]};
    }
    for (Outline &l : aux_inner_part(aux_scaled(set, {1 / widths[0], 1 / widths[1]}), unit)) {
        if (unit.cut) {
            l = aux_clip_box(std::move(l), *unit.cut);
        }
        for (Point &v : l) {
            v = {v[0] * widths[0], v[1] * widths[1]};
        }
        if (l.size() >= 3) {
            faces.push_back(std::move(l));
        }
    }
}

// The outlines into the shape; returns the polygons with an area.
Loops aux_add_outlines(const Figure::Layer &layer, Figure::RegionShape &shape) {
    Loops areas;
    for (const Outline &polygon : layer.polygons) {
        (polygon.size() < 3 ? shape.lines : shape.loops).push_back(polygon);
        if (polygon.size() >= 3) {
            areas.push_back(polygon);
        }
    }
    return areas;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Figure::RegionShape priv_banded_polygons(const Figure::Layer &layer,
                                         const std::array<double, 2> &widths) {
    // 1. the outlines, and the polygons with an area
    Figure::RegionShape shape;
    Loops areas = aux_add_outlines(layer, shape);
    // 2. the loops of a union are one set, their winding says which are holes
    if (layer.unify && areas.size() > 1) {
        aux_add_set_faces(areas, layer, widths, shape.faces);
        return shape;
    }
    // 3. else each polygon is a set, counter-clockwise, so that overlapping bands stay filled
    for (Outline &polygon : areas) {
        if (area(polygon) < 0) {
            std::reverse(polygon.begin(), polygon.end());
        }
        aux_add_set_faces({polygon}, layer, widths, shape.faces);
    }
    // 4. result
    return shape;
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
