// empty_set - lean::EmptySet, the empty set of n dimensions, and its oracle operations
//
// Syntax:
//           lean::EmptySet E(3);
//           bool b = E.contains(S);
//           lean::EmptySet F = E.lift(5, dims);
//
// Values:
//           the set is its dimension; it holds no scalar, so every answer is exact
//
// Operations:
//           one method per `emptySet.*` op of the oracle, named as CORA.cpp names CORA's. The
//           other operand of an op is a cora set: the oracle reads its dimension (plus, isequal)
//           and whether it is empty, a center without columns (contains, isIntersecting)
//
// See also: lean/request.h, lean/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   04-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"

#include <optional>

namespace cora::lean {

class Fullspace;

/// The empty set of n dimensions, and its operations of the oracle.
class EmptySet {
  public:
    /// The empty set of n dimensions.
    explicit EmptySet(int64_t n) : n_(n) {}

    /// The dimension of the empty set.
    int64_t dim() const noexcept { return n_; }

    /// The empty set of n dimensions.
    static EmptySet empty(int64_t n);

    /// The set operations of CORA's and_ and plus: the empty set, for a set S of the dimension.
    EmptySet intersect(const cora::sets::ContSet &S) const;

    /// The Minkowski sum of the empty set and another set.
    EmptySet plus(const cora::sets::ContSet &S) const;

    /// The convex hull with a box or a zonotope: that set itself.
    Interval convex_hull(const Interval &I) const;

    /// The convex hull of the empty set and another one.
    Zonotope convex_hull(const Zonotope &Z) const;

    /// Whether S is contained (true iff S is empty), whether S meets the set (never), and whether
    /// S is the empty set of the same dimension.
    bool contains(const cora::sets::ContSet &S, double tol = 0) const;

    /// Whether the empty set intersects another set.
    bool is_intersecting(const cora::sets::ContSet &S, double tol = 0) const;

    /// Whether the empty set equals another one.
    bool isequal(const cora::sets::ContSet &S, double tol = 0) const;

    /// The image under a matrix (m, n): the empty set of m dimensions; the support function:
    /// -Inf.
    EmptySet linear_map(const Tensor &M) const;

    /// The support function of the empty set in the direction dir.
    double support_function(const Tensor &dir, const std::string &type = "upper") const;

    /// Whether the set is also a set of the type "emptySet", "point", "origin" or "fullspace":
    /// true for "emptySet" only.
    bool representsa(const std::string &type, double tol = 0) const;

    /// Whether the empty set is bounded.
    bool is_bounded(double tol = 0) const;

    /// Whether the empty set has a nonempty interior.
    bool is_full_dim(double tol = 0) const;

    /// The center: nothing, as the set has no point.
    std::optional<Tensor> center() const;

    /// The interval hull (the crossed box of CORALean's Interval.empty), and the vertices (n, 0).
    Interval interval() const;

    /// The vertices of the empty set.
    Tensor vertices() const;

    /// The set in N dimensions at the coordinates dims (0-based), and the projection onto dims.
    EmptySet lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The projection of the empty set onto the dimensions dims.
    EmptySet project(const std::vector<int64_t> &dims) const;

    /// The empty set in N dimensions with its coordinates at the positions dims.
    EmptySet project_high_dim(int64_t N, const std::vector<int64_t> &proj) const;

    /// The radius and the volume (0, 0), and the complement (the whole space of the dimension).
    double radius() const;

    /// The volume of the empty set.
    double volume() const;

    /// The complement of the empty set.
    Fullspace complement() const;

  private:
    int64_t n_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
