// priv_union_outline - the outer outline of the union of convex pieces of the plane
//
// Each piece is reduced to its convex hull (planar_hull) and the pieces with an area are united
// exactly (union_polygons at resolution 0). The outer boundaries, counter-clockwise, are kept and
// the holes dropped, so that the outline encloses the union and may be non-convex; several regions
// are separated by a NaN row, as in Polygon(V). Pieces without an area (points and segments) only
// give the hull of all points.
//
// Syntax:
//           Tensor V = priv_union_outline(pieces, like);
//
// Inputs:
//           pieces - the vertices (..., 2) of convex pieces, one per tensor, NaN rows skipped
//           like - a tensor (batch..., n) of the set's backend
//
// Outputs:
//           V - the outline (p, 2), counter-clockwise; several regions separated by a NaN row
//
// See also: priv_union_outline.h, plotting::union_polygons, planar_hull, ContSet::vertices

// Authors:       Claude Opus 5.5
// Written:       10-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA unites the polygons of the pieces with MATLAB's polyshape

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_union_outline.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/geometry.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of a tensor as points of the plane, without NaN rows.
std::vector<Point> aux_points(const Tensor &P) {
    const std::vector<double> v = P.data();
    std::vector<Point> out;
    for (std::size_t k = 0; k + 1 < v.size(); k += 2) {
        if (!std::isnan(v[k]) && !std::isnan(v[k + 1])) {
            out.push_back({v[k], v[k + 1]});
        }
    }
    return out;
}

/// The hulls of the pieces with an area, and the hull of all points.
std::vector<Outline> aux_hulls(const std::vector<Tensor> &pieces, Outline &all) {
    std::vector<Outline> hulls;
    std::vector<Point> points;
    for (const Tensor &P : pieces) {
        const std::vector<Point> p = aux_points(P);
        points.insert(points.end(), p.begin(), p.end());
        Outline h = planar_hull(p);
        if (h.size() >= 3) {
            hulls.push_back(std::move(h));
        }
    }
    all = planar_hull(points);
    return hulls;
}

/// The points of an outline as rows.
std::vector<double> aux_flat(const Outline &o) {
    std::vector<double> rows;
    for (const Point &p : o) {
        rows.insert(rows.end(), p.begin(), p.end());
    }
    return rows;
}

/// The outer loops (counter-clockwise, a positive area) as rows, a NaN row between two.
std::vector<double> aux_rows(const std::vector<Outline> &loops) {
    std::vector<double> rows;
    for (const Outline &o : loops) {
        if (area(o) <= 0) {
            continue; // a hole: the outline encloses it
        }
        if (!rows.empty()) {
            rows.insert(rows.end(), 2, std::numeric_limits<double>::quiet_NaN());
        }
        const std::vector<double> loop = aux_flat(o);
        rows.insert(rows.end(), loop.begin(), loop.end());
    }
    return rows;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_union_outline(const std::vector<Tensor> &pieces, const Tensor &like) {
    // 1. the hulls of the pieces with an area, and the hull of all points
    Outline all;
    const std::vector<Outline> hulls = aux_hulls(pieces, all);
    // 2. the outer loops of the exact union; without an area the hull of all points
    const std::vector<double> rows =
        hulls.empty() ? aux_flat(all) : aux_rows(plotting::union_polygons(hulls, 0.0));
    // 3. a tensor (p, 2) like the set's
    return Tensor::like(like, rows, {static_cast<int64_t>(rows.size() / 2), 2});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
