// fullspace - the class of the whole space R^n, as CORA's fullspace
//
// A set that holds only its dimension n. Immutable: every operation returns a new set. n = 0 is
// allowed, as in CORA, which refuses the operations that need a point of R^0
// (Error::not_supported). A point p is the interval [p, p] wherever a set is an operand.
//
// Syntax:
//           Fullspace F(n);
//           Fullspace F = Fullspace::inf(n);
//           Set R = M * F;
//
// Operations:
//           inf, box, intersect, plus, convex_hull, contains, is_intersecting, isequal,
//           is_bounded, is_full_dim, enclose_points, lift, project_high_dim, linear_map,
//           complement, ball_radius, volume, representsa, generate_random, center, interval,
//           support_function, rand_point, project, vertices, vertices_3d, display (one file
//           each); the constructor checks its input (fullspace.cpp)
//
// See also: cora/cont_set/cont_set.h, cora/cont_set/interval/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/fullspace.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/dimension_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/global/tensor/tolerance.h"

#include <optional>
#include <string>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class EmptySet;

/// The whole space R^n.
class Fullspace : public detail::DimensionSet {
  public:
    /// The class id of Fullspace.
    static constexpr ClassId kClassId = ClassId::fullspace;


    // Construction --------------------------------------------------------------------------------

    /// The whole space of n >= 0 dimensions.
    explicit Fullspace(int64_t n);


    // Operations ----------------------------------------------------------------------------------

    /// The radius of the smallest ball around the set: Inf, NaN in R^0 (CORA's radius).
    double ball_radius() const;

    /// The smallest box around the set (CORA's box): the set itself.
    Fullspace box() const;

    /// The complement (CORA's not; `not` is a C++ keyword): the empty set of the dimension.
    EmptySet complement() const;

    /// Whether the set contains S: always. tol relaxes nothing, but is checked; default: the
    /// repository tolerance (docs/architecture.md). Error::not_supported in R^0.
    bool contains(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the whole space contains the set S, by the method: always.
    bool contains(const ContSet &S, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method, "contains");
        return contains(S, tol);
    }

    /// The convex hull with S: the whole space.
    Fullspace convex_hull(const ContSet &S) const;

    /// The whole space of the dimension of the points (..., N, n) (CORA's enclosePoints).
    static Fullspace enclose_points(const Tensor &points);

    /// The whole space of dimension n, or of a random dimension in 1..10 (CORA's randi(10)) from
    /// rng if dimension is not given (CORA's generateRandom).
    static Fullspace generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt);

    /// The whole space of n dimensions (CORA's fullspace.Inf).
    static Fullspace inf(int64_t n);

    /// The intersection with S (CORA's and_): S.
    Set intersect(const Set &S) const;

    /// Whether the set is bounded: only in R^0.
    bool is_bounded() const;

    /// Whether the set meets S: unless S is an empty interval. tol as contains.
    /// Error::not_supported in R^0.
    bool is_intersecting(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the whole space intersects the set S, by the method: unless S is empty.
    bool is_intersecting(const ContSet &S, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method, "is_intersecting");
        return is_intersecting(S, tol);
    }

    /// Whether S is the whole space of the same dimension: a Fullspace, or an Interval with all
    /// bounds infinite; false for any other set, for a point and for a different dimension. tol
    /// as contains.
    bool isequal(const ContSet &S, Tol tol = std::nullopt) const;

    /// The set in N >= n dimensions, the new ones unbounded (CORA's lift_): the whole space of N
    /// dimensions. dims (0-based, one position per dimension) is checked and otherwise unused.
    Fullspace lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The image under a matrix M (CORA's mtimes): the whole space of dimension m, or an interval
    /// with the zero rows of M at 0. An enclosure when M has not full row rank.
    Set linear_map(const Tensor &M) const;

    /// The image of the whole space under an interval matrix.
    Set linear_map(const Interval &) const;

    /// The Minkowski sum with S: the whole space, or the empty set of the dimension if S is empty
    /// (an EmptySet or an empty interval). Error::not_supported in R^0, unless S is an EmptySet.
    Set plus(const ContSet &S) const;

    /// The set in N dimensions with the new ones at 0 (CORA's projectHighDim_), the whole space
    /// again: so only N = n, as CORA, which refuses every other N with Error::not_defined ("cannot
    /// bound new dimensions at 0"). proj is checked as the dims of lift.
    Fullspace project_high_dim(int64_t N, const std::vector<int64_t> &proj) const;

    /// Whether the set is also a set of CORA's type (CORA's representsa_): true for "interval",
    /// "convexSet" and "fullspace", false for the others; tol is checked.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The volume: Inf, NaN in R^0 (CORA's volume_).
    double volume() const;

  protected:
    // Implementation of detail::DimensionSet ------------------------------------------------------

    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t N, Rng &rng) const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    std::vector<Outline> vertices_impl() const override;
    std::vector<std::vector<Point3>> vertices_3d_impl() const override;
    std::string display_impl() const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set translate_impl(const Tensor &v) const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
};


// Operators ---------------------------------------------------------------------------------------

/// The set scaled by the number s from either side (ContSet::times), in its own class.
Set operator*(double s, const Fullspace &S);

/// The whole space scaled by the number s from the right.
Set operator*(const Fullspace &S, double s);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
