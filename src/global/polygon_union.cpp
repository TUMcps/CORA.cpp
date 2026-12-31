// polygon_union - the union of polygons as closed loops
//
// The union is its boundary: the parts of the edges that no other polygon covers. Each polygon is
// convex (a non-convex one is cut into triangles first), so the part of an edge inside another
// polygon is one interval, found by clipping the edge against the polygon's half-planes. The
// uncovered pieces keep their direction and chain into loops.
//
// Syntax:
//           loops = union_polygons(polygons);
//           loops = union_polygons(polygons, resolution);
//
// Inputs:
//           polys - polygons that may overlap, touch or share edges
//           resolution - the share of the extent below which corners are dropped; optional,
//             default: numerics::kPlotResolution
//
// Outputs:
//           union - outer boundaries counter-clockwise, holes clockwise
//
// See also: cora/global/geometry.h, thin_polygon, plotting::Figure

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's polyshape union, written out for the plots and the outlines of sets.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/tensor/tolerance.h"
#include "global/private/priv_polygon_union.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Polygons ----------------------------------------------------------------------------------------

// A convex polygon with what makes tests fast: bounds, inner and outer disc and polygon.
struct Convex {
    Outline corners; // counter-clockwise
    Outline core;
    std::vector<std::pair<Point, Point>> lines; // some edges, as points a -> b
    double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
    Point center = {0, 0};
    double inner = 0, outer = 0;

    explicit Convex(Outline p) : corners(std::move(p)) {
        // The bounds and the mean of the corners.
        for (const Point &v : corners) {
            x0 = std::min(x0, v[0]);
            x1 = std::max(x1, v[0]);
            y0 = std::min(y0, v[1]);
            y1 = std::max(y1, v[1]);
            center = {center[0] + v[0] / static_cast<double>(corners.size()),
                      center[1] + v[1] / static_cast<double>(corners.size())};
        }
        const std::size_t step = std::max<std::size_t>(1, corners.size() / 16);
        for (std::size_t i = 0; i < corners.size(); i += step) {
            core.push_back(corners[i]);
            lines.emplace_back(corners[i], corners[(i + 1) % corners.size()]);
        }
        // The distance from the center to the nearest edge line, and to the farthest corner.
        inner = 1e300;
        for (std::size_t i = 0; i < corners.size(); ++i) {
            const Point &a = corners[i], &b = corners[(i + 1) % corners.size()];
            inner = std::min(inner, cross(sub(b, a), sub(center, a)) / norm(sub(b, a)));
            outer = std::max(outer, norm(sub(corners[i], center)));
        }
    }

    bool meets(const Convex &o, double eps) const {
        return x0 <= o.x1 + eps && o.x0 <= x1 + eps && y0 <= o.y1 + eps && o.y0 <= y1 + eps;
    }
};

// Counter-clockwise, without repeated neighbors.
Outline aux_ccw(const Outline &polygon, double eps) {
    Outline p;
    for (const Point &v : polygon) {
        if (p.empty() || norm(sub(v, p.back())) > eps) {
            p.push_back(v);
        }
    }
    while (p.size() > 1 && norm(sub(p.front(), p.back())) <= eps) {
        p.pop_back();
    }
    if (area(p) < 0) {
        std::reverse(p.begin(), p.end());
    }
    return p;
}

// Whether every corner turns left, or goes straight on.
bool aux_is_convex(const Outline &p, double eps) {
    for (std::size_t i = 0; i < p.size(); ++i) {
        const Point &a = p[i], &b = p[(i + 1) % p.size()], &c = p[(i + 2) % p.size()];
        if (cross(sub(b, a), sub(c, b)) < -eps * norm(sub(b, a)) * norm(sub(c, b))) {
            return false;
        }
    }
    return true;
}

// Whether the point is inside the triangle (counter-clockwise), on its edges included.
bool aux_in_triangle(const Point &p, const Point &a, const Point &b, const Point &c) {
    return cross(sub(b, a), sub(p, a)) >= 0 && cross(sub(c, b), sub(p, b)) >= 0 &&
           cross(sub(a, c), sub(p, c)) >= 0;
}

// The triangles of a simple polygon by cutting off ears; none if it is not simple.
std::vector<Outline> aux_triangles(const Outline &p, double eps) {
    std::vector<std::size_t> idx(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) {
        idx[i] = i;
    }
    std::vector<Outline> out;
    while (idx.size() > 3) {
        bool cut = false;
        for (std::size_t k = 0; k < idx.size() && !cut; ++k) {
            const Point &a = p[idx[(k + idx.size() - 1) % idx.size()]], &b = p[idx[k]],
                        &c = p[idx[(k + 1) % idx.size()]];
            if (cross(sub(b, a), sub(c, b)) <= eps * eps) {
                continue; // not a convex corner
            }
            bool empty = true;
            for (std::size_t j : idx) {
                if (&p[j] != &a && &p[j] != &b && &p[j] != &c && aux_in_triangle(p[j], a, b, c)) {
                    empty = false;
                }
            }
            if (!empty) {
                continue;
            }
            out.push_back({a, b, c});
            idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(k));
            cut = true;
        }
        if (!cut) {
            return {};
        }
    }
    out.push_back({p[idx[0]], p[idx[1]], p[idx[2]]});
    return out;
}

// The convex polygons of the input, counter-clockwise; none if one cannot be cut into convex parts.
std::optional<std::vector<Convex>> aux_convex_polygons(const std::vector<Outline> &polygons,
                                                       double eps) {
    std::vector<Convex> out;
    for (const Outline &given : polygons) {
        const Outline p = aux_ccw(given, eps);
        if (p.size() < 3 || std::abs(area(p)) <= eps * eps) {
            continue;
        }
        if (aux_is_convex(p, numerics::kConvexCorner)) {
            out.emplace_back(p);
            continue;
        }
        const std::vector<Outline> parts = aux_triangles(p, eps);
        if (parts.empty()) {
            return std::nullopt;
        }
        for (const Outline &t : parts) {
            if (area(t) > eps * eps) {
                out.emplace_back(t);
            }
        }
    }
    return out;
}


// Edges -------------------------------------------------------------------------------------------

// Whether the point is inside the polygon by more than eps.
bool aux_deep_inside(const Point &p, const Outline &poly, double eps) {
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const Point &a = poly[i], &b = poly[(i + 1) % poly.size()];
        if (cross(sub(b, a), sub(p, a)) <= eps * norm(sub(b, a))) {
            return false;
        }
    }
    return true;
}

// Where the edge from P along d (t in [0, 1]) lies in the convex polygon J: [t0, t1], per edge.
bool aux_inside(const Point &P, const Point &d, const Convex &J, bool lower, double eps, double &t0,
                double &t1) {
    const Point Q = {P[0] + d[0], P[1] + d[1]};
    // An edge between two points deep inside the polygon (its disc, or its core) is all inside.
    const bool in_disc =
        norm(sub(P, J.center)) < J.inner - eps && norm(sub(Q, J.center)) < J.inner - eps;
    if (in_disc || (aux_deep_inside(P, J.core, eps) && aux_deep_inside(Q, J.core, eps))) {
        t0 = 0;
        t1 = 1;
        return true;
    }
    if (segment_distance(J.center, P, Q) > J.outer + eps) {
        return false;
    }
    for (const auto &[a, b] : J.lines) { // beyond one of the lines of the polygon: outside it
        const Point f = sub(b, a);
        const double len = norm(f);
        if (cross(f, sub(P, a)) < -eps * len && cross(f, sub(Q, a)) < -eps * len) {
            return false;
        }
    }
    t0 = 0;
    t1 = 1;
    for (std::size_t i = 0; i < J.corners.size(); ++i) {
        const Point &a = J.corners[i], &b = J.corners[(i + 1) % J.corners.size()];
        const Point f = sub(b, a);
        const double len = norm(f);
        const double g0 = cross(f, sub(P, a)) / len, g1 = cross(f, sub(Q, a)) / len;
        if (std::abs(g0) <= eps && std::abs(g1) <= eps) { // along the edge
            if (dot(f, d) > 0 && !lower) {
                return false;
            }
            continue;
        }
        if (g0 < -eps && g1 < -eps) {
            return false;
        }
        if (g1 == g0) {
            continue;
        }
        // The edge crosses the line at t: it is inside after t if the distance rises, else before.
        const double t = -g0 / (g1 - g0);
        if (g1 > g0) {
            t0 = std::max(t0, t);
        } else {
            t1 = std::min(t1, t);
        }
        if (t1 <= t0) {
            return false;
        }
    }
    return true;
}

struct Piece {
    Point a, b;
};

// The polygons whose bounds meet those of each polygon, by a sweep over the left bounds.
std::vector<std::vector<std::size_t>> aux_neighbors(const std::vector<Convex> &polys, double eps) {
    std::vector<std::size_t> order(polys.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t p, std::size_t q) { return polys[p].x0 < polys[q].x0; });
    std::vector<std::vector<std::size_t>> near(polys.size());
    for (std::size_t a = 0; a < order.size(); ++a) {
        for (std::size_t b = a + 1;
             b < order.size() && polys[order[b]].x0 <= polys[order[a]].x1 + eps; ++b) {
            if (polys[order[a]].meets(polys[order[b]], eps)) {
                near[order[a]].push_back(order[b]);
                near[order[b]].push_back(order[a]);
            }
        }
    }
    return near;
}

// The pieces of the edges of polygon i that no other polygon covers.
void aux_boundary_pieces(const std::vector<Convex> &polys, const std::vector<std::size_t> &near,
                         std::size_t i, double eps, std::vector<Piece> &out) {
    const Outline &poly = polys[i].corners;
    for (std::size_t k = 0; k < poly.size(); ++k) {
        const Point &p = poly[k], &q = poly[(k + 1) % poly.size()];
        const Point d = sub(q, p);
        const double slack = eps / norm(d);
        std::vector<std::pair<double, double>> covered;
        for (std::size_t j : near) {
            double t0 = 0, t1 = 0;
            if (aux_inside(p, d, polys[j], j < i, eps, t0, t1)) {
                covered.emplace_back(t0, t1);
            }
        }
        std::sort(covered.begin(), covered.end());
        // Walk along the edge: what lies before the next covered interval is a piece.
        double at = 0;
        auto emit = [&](double from, double to) {
            if (to - from > slack) {
                out.push_back({{p[0] + from * d[0], p[1] + from * d[1]},
                               {p[0] + to * d[0], p[1] + to * d[1]}});
            }
        };
        for (const auto &[t0, t1] : covered) {
            if (t0 > at) {
                emit(at, t0);
            }
            at = std::max(at, t1);
        }
        emit(at, 1.0);
    }
}


// Loops -------------------------------------------------------------------------------------------

// Chains the directed pieces into closed loops; false if one does not close.
bool aux_chain(const std::vector<Piece> &pieces, double eps, std::vector<Outline> &loops) {
    const double cell = 8 * eps;
    auto key = [&](const Point &p) {
        return std::make_pair(static_cast<long long>(std::floor(p[0] / cell)),
                              static_cast<long long>(std::floor(p[1] / cell)));
    };
    auto hash = [](const std::pair<long long, long long> &k) {
        return std::hash<long long>()(k.first * 1000003LL + k.second);
    };
    std::unordered_map<std::pair<long long, long long>, std::vector<std::size_t>, decltype(hash)>
        starts(16, hash);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        starts[key(pieces[i].a)].push_back(i);
    }
    std::vector<bool> used(pieces.size(), false);
    // The first unused piece that starts within 4 eps of p.
    auto next_from = [&](const Point &p) -> long {
        const auto [kx, ky] = key(p);
        for (long long dx = -1; dx <= 1; ++dx) {
            for (long long dy = -1; dy <= 1; ++dy) {
                const auto found = starts.find({kx + dx, ky + dy});
                if (found == starts.end()) {
                    continue;
                }
                for (std::size_t i : found->second) {
                    if (!used[i] && norm(sub(pieces[i].a, p)) <= 4 * eps) {
                        return static_cast<long>(i);
                    }
                }
            }
        }
        return -1;
    };
    // Start a loop at every unused piece and follow it until it comes back.
    for (std::size_t first = 0; first < pieces.size(); ++first) {
        if (used[first]) {
            continue;
        }
        Outline loop = {pieces[first].a};
        used[first] = true;
        Point end = pieces[first].b;
        while (norm(sub(end, loop[0])) > 4 * eps) {
            const long i = next_from(end);
            if (i < 0) {
                return false;
            }
            used[static_cast<std::size_t>(i)] = true;
            loop.push_back(pieces[static_cast<std::size_t>(i)].a);
            end = pieces[static_cast<std::size_t>(i)].b;
        }
        loops.push_back(std::move(loop));
    }
    return true;
}


// Steps -------------------------------------------------------------------------------------------

// The bounds x0, x1, y0, y1 of all points.
std::array<double, 4> aux_bounds(const std::vector<Outline> &polygons) {
    double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
    for (const Outline &p : polygons) {
        for (const Point &v : p) {
            x0 = std::min(x0, v[0]);
            x1 = std::max(x1, v[0]);
            y0 = std::min(y0, v[1]);
            y1 = std::max(y1, v[1]);
        }
    }
    return {x0, x1, y0, y1};
}

// Corners that the picture cannot show are dropped first: fewer edges to test.
std::vector<Outline> aux_thinned(const std::vector<Outline> &given, double resolution,
                                 const std::array<double, 4> &bounds) {
    std::vector<Outline> polygons;
    polygons.reserve(given.size());
    for (const Outline &p : given) {
        polygons.push_back(thin_polygon(
            p, {resolution * (bounds[1] - bounds[0]), resolution * (bounds[3] - bounds[2])}));
    }
    return polygons;
}

// The polygons with an area, as they are drawn, without repeated neighbors.
std::vector<Outline> aux_visible(const std::vector<Outline> &polygons, double eps) {
    std::vector<Outline> same;
    for (const Outline &p : polygons) {
        if (const Outline q = aux_ccw(p, eps); q.size() >= 3) {
            same.push_back(q);
        }
    }
    return same;
}

/// The boundary of the union: what is left of the edges, chained into loops; none if they do not
/// close.
std::optional<std::vector<Outline>> aux_boundary_loops(const std::vector<Convex> &polys,
                                                       double eps) {
    const std::vector<std::vector<std::size_t>> near = aux_neighbors(polys, eps);
    std::vector<Piece> pieces;
    for (std::size_t i = 0; i < polys.size(); ++i) {
        aux_boundary_pieces(polys, near[i], i, eps, pieces);
    }
    std::vector<Outline> loops;
    if (!aux_chain(pieces, eps, loops)) {
        return std::nullopt;
    }
    return loops;
}

// The corners of the convex polygons.
std::vector<Outline> aux_corners(const std::vector<Convex> &polys) {
    std::vector<Outline> same;
    same.reserve(polys.size());
    for (const Convex &c : polys) {
        same.push_back(c.corners);
    }
    return same;
}

// The loops without the corners the picture cannot show; a loop of fewer than three corners goes.
std::vector<Outline> aux_thin_loops(const std::vector<Outline> &loops, double eps) {
    std::vector<Outline> out;
    for (const Outline &loop : loops) {
        Outline thin = thin_polygon(loop, {eps, eps});
        if (thin.size() >= 3) {
            out.push_back(std::move(thin));
        }
    }
    return out;
}


// Nonzero winding ---------------------------------------------------------------------------------

// The edges of the loops that are longer than eps.
std::vector<Piece> aux_edges(const std::vector<Outline> &loops, double eps) {
    std::vector<Piece> edges;
    for (const Outline &l : loops) {
        for (std::size_t i = 0; i < l.size(); ++i) {
            const Point &a = l[i], &b = l[(i + 1) % l.size()];
            if (norm(sub(b, a)) > eps) {
                edges.push_back({a, b});
            }
        }
    }
    return edges;
}

// Cuts e where f crosses it, and where an end of f lies on it.
void aux_cut(const Piece &e, const Piece &f, double eps, std::vector<double> &at) {
    const Point d = sub(e.b, e.a), g = sub(f.b, f.a);
    for (const Point &p : {f.a, f.b}) {
        if (segment_distance(p, e.a, e.b) <= eps) {
            at.push_back(dot(sub(p, e.a), d) / dot(d, d));
        }
    }
    const double side0 = cross(d, sub(f.a, e.a)), side1 = cross(d, sub(f.b, e.a));
    const double mine0 = cross(g, sub(e.a, f.a)), mine1 = cross(g, sub(e.b, f.a));
    if (side0 * side1 < 0 && mine0 * mine1 < 0) {
        at.push_back(mine0 / (mine0 - mine1));
    }
}

// The edges cut wherever another one meets them, by a sweep over their left ends.
std::vector<Piece> aux_split(std::vector<Piece> edges, double eps) {
    const auto left = [](const Piece &e) { return std::min(e.a[0], e.b[0]); };
    std::sort(edges.begin(), edges.end(),
              [&](const Piece &e, const Piece &f) { return left(e) < left(f); });
    std::vector<std::vector<double>> at(edges.size(), {0.0, 1.0});
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const double right = std::max(edges[i].a[0], edges[i].b[0]) + eps;
        for (std::size_t j = i + 1; j < edges.size() && left(edges[j]) <= right; ++j) {
            aux_cut(edges[i], edges[j], eps, at[i]);
            aux_cut(edges[j], edges[i], eps, at[j]);
        }
    }
    // the parts longer than the chaining tolerance
    std::vector<Piece> parts;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        std::sort(at[i].begin(), at[i].end());
        const Point a = edges[i].a, d = sub(edges[i].b, a);
        double from = 0;
        for (const double t : at[i]) {
            if (t <= 1 && (t - from) * norm(d) > 4 * eps) {
                parts.push_back(
                    {{a[0] + from * d[0], a[1] + from * d[1]}, {a[0] + t * d[0], a[1] + t * d[1]}});
                from = t;
            }
        }
    }
    return parts;
}

// The edges by horizontal strips, so that a winding number looks at few of them.
struct Strips {
    double y0 = 0, height = 1;
    std::vector<std::vector<Piece>> strips;

    Strips(const std::vector<Piece> &edges, const std::array<double, 4> &box)
        : y0(box[2]), strips(1 + edges.size() / 8) {
        height = std::max(box[3] - box[2], numerics::kTiny) / static_cast<double>(strips.size());
        for (const Piece &e : edges) {
            const std::size_t last = at(std::max(e.a[1], e.b[1]));
            for (std::size_t k = at(std::min(e.a[1], e.b[1])); k <= last; ++k) {
                strips[k].push_back(e);
            }
        }
    }

    std::size_t at(double y) const {
        const double top = static_cast<double>(strips.size() - 1);
        return static_cast<std::size_t>(std::clamp((y - y0) / height, 0.0, top));
    }

    int winding(const Point &p) const {
        int w = 0;
        for (const Piece &e : strips[at(p[1])]) {
            const double side = cross(sub(e.b, e.a), sub(p, e.a));
            w += e.a[1] <= p[1] && e.b[1] > p[1] && side > 0 ? 1 : 0;
            w -= e.b[1] <= p[1] && e.a[1] > p[1] && side < 0 ? 1 : 0;
        }
        return w;
    }
};

// Each piece once: parts of edges that run along each other are alike.
void aux_drop_twins(std::vector<Piece> &pieces, double eps) {
    std::sort(pieces.begin(), pieces.end(),
              [](const Piece &p, const Piece &q) { return p.a < q.a; });
    std::vector<Piece> out;
    for (const Piece &p : pieces) {
        bool twin = false;
        for (auto q = out.rbegin(); q != out.rend() && p.a[0] - q->a[0] <= 4 * eps && !twin; ++q) {
            twin = norm(sub(p.a, q->a)) <= 4 * eps && norm(sub(p.b, q->b)) <= 4 * eps;
        }
        if (!twin) {
            out.push_back(p);
        }
    }
    pieces = std::move(out);
}

// The parts with wound points on one side only, those to their left; clean if winding is 0 or 1.
std::vector<Piece> aux_wound_border(const std::vector<Outline> &loops, double eps, bool &clean) {
    const std::vector<Piece> edges = aux_edges(loops, eps);
    const Strips around(edges, aux_bounds(loops));
    std::vector<Piece> border;
    clean = true;
    // the winding number a little to both sides of the middle of every part
    for (const Piece &p : aux_split(edges, eps)) {
        const Point d = sub(p.b, p.a);
        const double s = 8 * eps / norm(d);
        const Point m = {(p.a[0] + p.b[0]) / 2, (p.a[1] + p.b[1]) / 2};
        const int left = around.winding({m[0] - s * d[1], m[1] + s * d[0]});
        const int right = around.winding({m[0] + s * d[1], m[1] - s * d[0]});
        clean = clean && (left == 0 || left == 1) && (right == 0 || right == 1);
        if ((left != 0) != (right != 0)) {
            border.push_back(left != 0 ? p : Piece{p.b, p.a});
        }
    }
    return border;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Union -------------------------------------------------------------------------------------------

std::optional<std::vector<Outline>> nonzero_loops(const std::vector<Outline> &loops) {
    // 1. the distance below which points are one
    const std::array<double, 4> box = aux_bounds(loops);
    const double eps =
        numerics::kUnionExtent * std::max({box[1] - box[0], box[3] - box[2], numerics::kTiny});
    // 2. the border of the points the loops wind around
    bool clean = true;
    std::vector<Piece> border = aux_wound_border(loops, eps, clean);
    // 3. loops that are that border stay as they are
    if (clean) {
        return loops;
    }
    // 4. else the border, each part once, chained
    aux_drop_twins(border, eps);
    std::vector<Outline> chained;
    const bool closed = aux_chain(border, eps, chained);
    // 5. none if it does not close
    return closed ? std::optional(aux_thin_loops(chained, eps)) : std::nullopt;
}

std::optional<std::vector<Outline>> union_closed_loops(const std::vector<Outline> &given) {
    // 1. the distance below which points are one
    const std::array<double, 4> box = aux_bounds(given);
    const double eps =
        numerics::kUnionExtent * std::max({box[1] - box[0], box[3] - box[2], numerics::kTiny});
    // 2. the convex parts
    const std::optional<std::vector<Convex>> polys = aux_convex_polygons(given, eps);
    // 3. the boundary of their union, chained into loops
    const std::optional<std::vector<Outline>> loops =
        polys ? aux_boundary_loops(*polys, eps) : std::nullopt;
    // 4. without the corners that rounding added; none if the loops do not close
    return loops ? std::optional(aux_thin_loops(*loops, eps)) : std::nullopt;
}

std::vector<Outline> union_polygons(const std::vector<Outline> &given, double resolution) {
    // 1. the extent of the picture
    const std::array<double, 4> box = aux_bounds(given);
    // 2. the distance below which points are one
    const double eps =
        numerics::kUnionExtent * std::max({box[1] - box[0], box[3] - box[2], numerics::kTiny});
    // 3. fewer corners, fewer edges to test
    const std::vector<Outline> polygons = aux_thinned(given, resolution, box);
    // 4. the polygons with an area, convex and counter-clockwise
    const std::optional<std::vector<Convex>> polys = aux_convex_polygons(polygons, eps);
    // 5. nothing to unite: the polygons as they are
    if (!polys || polys->size() < 2) {
        return aux_visible(polygons, eps);
    }
    // 6. the boundary of the union, chained into loops
    const std::optional<std::vector<Outline>> loops = aux_boundary_loops(*polys, eps);
    // 7. the loops do not close: the input polygons
    if (!loops) {
        return aux_corners(*polys);
    }
    // 8. the loops that the picture can show
    return aux_thin_loops(*loops, eps);
}

std::vector<Outline> union_polygons(const std::vector<Outline> &given) {
    // 1. the union at the resolution of a plot
    return union_polygons(given, numerics::kPlotResolution);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
