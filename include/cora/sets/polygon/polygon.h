// polygon - the class of polygons, possibly non-convex regions of the plane
//
//           G = P_1 u ... u P_k,  P_i convex polygons in R^2
//
// A list of convex pieces, each a Polytope in vertex form (p, 2), whose union is the region. A
// boundary is cut into convex pieces. The maps, sums and predicates act on the pieces and are
// conservative where noted (convexity, equality); the Boolean operations, the area and the centroid
// clip the pieces exactly up to rounding. Immutable and not a batch. The constructor refuses a
// region inside another; the holes that unions and differences leave are returned by get_holes.
//
// Syntax:
//           Polygon pgon(pieces);
//           Polygon pgon(V);
//           Polygon pgon(S);
//           Polygon pgon(E);
//           Polygon pgon(E, N);
//           Polygon pgon = Polygon::empty();
//           Polygon pgon = Polygon::empty(n);
//
// Inputs:
//           E - a planar ellipsoid, single and not empty
//           N - the number of vertices of the polygon of E, at least 3; optional, default 1000
//           pieces - convex polytopes of two dimensions, bounded, none a batch; a halfspace
//             polytope is kept by its vertices; none: the empty polygon
//           V - the boundary (p, 2), one vertex per row, in either orientation; NaN rows separate
//             regions; a convex boundary is one piece, a simple non-convex one is cut into convex
//             pieces (ear clipping, merged greedily)
//           S - a set of dimension 2, bounded, not a batch
//           n - the dimension, 2
//
// Outputs:
//           pgon - the union of the pieces; the region inside the boundary; the region of the
//             outline of S, cut into convex pieces if S is not convex; the empty polygon (no piece)
//
// See also: cora/sets/polytope/polytope.h, cora/sets/cont_set/cont_set.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   08-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/polygon.m
// CORA: contSet/@polygon/dim.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

class Ellipsoid;

/// The polygon: a possibly non-convex region of the plane, a union of convex pieces.
class Polygon : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<Polytope> pieces_; ///< the convex pieces whose union is the polygon
    Tensor like_; ///< (0, 2), of the pieces' backend and dtype, which new tensors are made like

  public:
    /// The class id of Polygon.
    static constexpr ClassId kClassId = ClassId::polygon;


    // Construction --------------------------------------------------------------------------------

    /// The union of convex pieces of the plane: polytopes of two dimensions, each bounded; a
    /// halfspace polytope is kept by its vertices. None: the empty set.
    explicit Polygon(const std::vector<Polytope> &pieces);

    /// The region inside the boundary V (p, 2), one vertex per row, in either orientation; NaN rows
    /// separate regions. A convex boundary is one piece, a simple non-convex one is cut into convex
    /// pieces (ear clipping, merged greedily).
    explicit Polygon(const Tensor &V);

    /// A two-dimensional set as a polygon: its outline, cut into convex pieces if it is not convex.
    explicit Polygon(const ContSet &S);

    /// A planar ellipsoid as the polygon of N points of its boundary (default 1000):
    /// Ellipsoid::polygon.
    explicit Polygon(const Ellipsoid &E, int64_t N = 1000);


    // Basic ---------------------------------------------------------------------------------------

    /// The convex pieces, in their order, and their number.
    const std::vector<Polytope> &pieces() const noexcept { return pieces_; }

    /// The number of convex pieces.
    int64_t num_pieces() const noexcept { return int64_t(pieces_.size()); }

    /// A tensor (0, 2) of the pieces' backend and dtype, which new tensors are made like.
    const Tensor &like() const noexcept { return like_; }


    // Operations ----------------------------------------------------------------------------------

    /// Whether the polygon holds each point of p (..., N, 2), or the one point (2): some vertex
    /// triangle of a piece holds it. A mask (..., N). Only tol = 0 is available (default: unset).
    Mask contains(const Tensor &p, Tol tol = std::nullopt) const;

    /// The convex hull of the pieces: the vertex polytope of the vertices of every piece, in their
    /// order.
    Polytope convex_hull() const;

    /// The polygon as a polytope, if it is convex.
    Polytope polytope() const;

    /// The empty polygon: no piece; n must be 2.
    static Polygon empty(int64_t n = 2);

    /// The polygon of the convex hull of the points (N, 2), one per row: one piece.
    static Polygon enclose_points(const Tensor &points);

    /// A polygon enlarged by d: summed with the 32-gon circumscribing the disc of radius d (holds
    /// all points within d). A negative d shrinks: the points whose 32-gon of radius -d stays in.
    Polygon expand_boundaries(double d) const;

    /// A random convex polygon: the hull of nr_points (at least 3, default 100) random points.
    static Polygon generate_random(Rng &rng, int64_t nr_points = 100);

    /// The holes: the inner rings of the boundary, one polygon each.
    std::vector<Polygon> get_holes() const;

    /// The groups of pieces that meet, one polygon each, in the order of their first piece.
    std::vector<Polygon> get_regions() const;

    /// The Hausdorff distance to a polygon: the largest distance of a vertex of one to the other.
    double hausdorff_distance(const Polygon &S) const;

    /// The Hausdorff distance to the points (N, 2): the largest distance of a point to the polygon.
    double hausdorff_distance(const Tensor &points) const;

    /// The intersection: every pair of pieces clipped, exactly up to rounding.
    Polygon intersect(const Polygon &S) const;

    /// Whether the polygon is convex: no piece, or one piece holds all; true means convex, false
    /// may still be convex.
    bool is_convex() const;

    /// Whether the polygons meet: false only if every pair of pieces is separated strictly along
    /// the normal of a vertex difference.
    bool is_intersecting(const Polygon &S, Tol tol = std::nullopt) const;

    /// Whether every piece of each polygon lies in a piece of the other: true means the same
    /// region; false may still be the same region.
    bool isequal(const Polygon &S, Tol tol = std::nullopt) const;

    /// The convex hulls of every pair of pieces, one of each.
    Polygon linear_combination(const Polygon &S) const;

    /// The points x with x + S inside the polygon, see mink_diff.cpp.
    Polygon mink_diff(const Polygon &S) const;

    /// The polygon shifted by -p.
    Polygon mink_diff(const Tensor &p) const;

    using ContSet::mink_diff;

    /// The Minkowski sum with a polygon (every pair of pieces, all vertex sums) or a point (2).
    Polygon plus(const Polygon &S) const;

    /// The polygon shifted by the point p.
    Polygon plus(const Tensor &p) const;

    /// A polygon that holds {(x' Q_1 x, x' Q_2 x) : x in this}, see quad_map.cpp.
    Polygon quad_map(const std::vector<Tensor> &Q) const;

    /// A polygon that holds {(x1' Q_1 x2, x1' Q_2 x2) : x1 in this, x2 in S}.
    Polygon quad_map(const Polygon &S, const std::vector<Tensor> &Q) const;

    /// The polygon without the vertices of its pieces that turn by an angle of sine at most tol.
    Polygon remove_collinear_points(double tol = 0.0) const;

    /// Whether the polygon is also a set of the kind `type`: "emptySet" (no piece has a vertex),
    /// "point" or "origin" (all vertices agree up to the distance tol, default 0), "polygon"
    /// always and "fullspace" never.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The difference: every piece cut by the pieces of S.
    Polygon set_difference(const Polygon &S) const;

    /// The pieces themselves, each convex.
    std::vector<Polytope> split_into_convex_sets() const;

    /// Triangles that cover the polygon without overlap: the fan of the hull of every piece, after
    /// the pieces are made disjoint.
    std::vector<Polytope> triangulation() const;

    /// The union: the pieces of both.
    Polygon unite(const Polygon &S) const;

    /// The area of the region: the pieces made disjoint by clipping, summed.
    double volume() const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    // The unchecked implementations of the ContSet interface and its generic operations.
    int64_t dim_impl() const override { return 2; }
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set translate_impl(const Tensor &v) const override;
    Interval interval_impl() const override;
    // the random points, the vertices and the predicates
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override;
    Tensor rand_point_all_impl() const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;

    /// lift and project_high_dim: only into the plane, see lift.cpp.
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const override;

    /// compact's methods.
    std::optional<std::vector<std::string>> compact_methods_impl() const override;

    /// compact of the polygon.
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;

    /// mink_diff by a set, as a polygon.
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Tensor volume_impl(const std::string &, int) const override {
        return volume_number_impl(volume());
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The pieces as they are, checked by the public constructor.
    struct Unchecked {};

    Polygon(Unchecked, std::vector<Polytope> pieces, Tensor like);
    friend Polygon priv_polygon(std::vector<Polytope> pieces, const Tensor &like);
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
