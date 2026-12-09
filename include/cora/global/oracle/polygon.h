// polygon - lean::Polygon, a polygon of exact values, computed by CORALean
//
// Syntax:
//           lean::Polygon pgon(cora_polygon);
//           lean::Polygon r = pgon.plus(other);
//           r.nominal();
//
// Parts:
//           the oracle's polygon is a list of lean vertex polytopes, each with its own error
//           interval (at dtype nearest they are empty)
//
// Crossing:
//           nominal() returns the pieces as a cora::sets::Polygon, exactly or throws
//
// See also: lean/polytope.h, lean/request.h, cora/cont_set/polygon/polygon.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/json.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::lean {

/// A polygon of exact values, computed by CORALean.
class Polygon {
  public:
    /// An exact polygon (empty error intervals) in the current dtype, piece by piece.
    Polygon(const cora::sets::Polygon &pgon);

    /// The polygon of its convex pieces.
    Polygon(std::string dtype, std::vector<Polytope> pieces);

    /// The element type of the values.
    const std::string &dtype() const noexcept { return dtype_; }

    /// The convex pieces of the polygon.
    const std::vector<Polytope> &pieces() const noexcept { return pieces_; }

    /// The pieces as a cora::sets::Polygon; throws if an error interval is not empty or a value no
    /// double.
    cora::sets::Polygon nominal() const;


    // Operations ---------------------------------------------------------------------------------

    /// The maps and sums of CORALean's Polygon: M pgon, diag(factor) pgon, the pairwise sums, the
    /// translate by -p, the union, the pairwise hulls and the swap or copy of the coordinates.
    Polygon linear_map(const Tensor &M) const;

    /// The product of the polygon and another one.
    Polygon times(const Tensor &factor) const;

    /// The Minkowski sum of the polygon and another set.
    Polygon plus(const Polygon &other) const;

    /// The difference of the polygon and another one.
    Polygon minus(const Tensor &p) const;

    /// The union of the polygon and another one, enclosed.
    Polygon unite(const Polygon &other) const;

    /// The linear combination of the polygon and another one.
    Polygon linear_combination(const Polygon &other) const;

    /// The projection of the polygon onto the dimensions dims.
    Polygon project(const std::vector<int64_t> &dims) const;

    /// The empty polygon of n dimensions.
    static Polygon empty();

    /// The hull of the pieces, their interval enclosure, the stored pieces and vertices (2, k), the
    /// support bound.
    Polytope convex_hull() const;

    /// The interval enclosure of the polygon.
    Interval interval() const;

    /// The polygon split into convex sets.
    std::vector<Polytope> split_into_convex_sets() const;

    /// The vertices of the polygon.
    cora::Tensor vertices() const;

    /// The support function of the polygon in the direction dir.
    double support_function(const Tensor &dir) const;

    /// The predicates: a point held, disjointness proven, pieces covering each other, one piece
    /// holding all, an interior, no vertex.
    bool contains(const Tensor &point) const;

    /// Whether the polygon is disjoint from another one.
    bool is_disjoint(const Polygon &other) const;

    /// Whether the polygon equals another one.
    bool isequal(const Polygon &other) const;

    /// Whether the polygon is convex.
    bool is_convex() const;

    /// Whether the polygon has a nonempty interior.
    bool is_full_dim() const;

    /// Whether the polygon is bounded.
    bool is_bounded() const;

    /// Whether the polygon represents the empty set.
    bool represents_empty_set() const;


    // Wire ---------------------------------------------------------------------------------------

    /// The polygon as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The polygon of a JSON value of the wire format of the oracle.
    static Polygon from_json(const std::string &dtype, const Json &j);

  private:
    std::string dtype_;
    std::vector<Polytope> pieces_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
