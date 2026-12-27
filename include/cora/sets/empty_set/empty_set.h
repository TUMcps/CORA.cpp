// empty_set - the class of the empty set of n dimensions
//
//           E = {} in R^n
//
// A set without points: its only data is the dimension n. Immutable: every operation returns a new
// set. It has no batch (it holds no tensor). Its center is NaN (n), as the empty interval's, and it
// has no random points: the shape is (0, n).
//
// Syntax:
//           EmptySet E(n);
//           EmptySet E = EmptySet::empty(n);
//           EmptySet E = EmptySet::generate_random(rng);
//           EmptySet E = EmptySet::generate_random(rng, n);
//
// Inputs:
//           n - the dimension, an integer >= 0
//           rng - the generator of the random numbers
//
// Outputs:
//           E - the empty set of n dimensions; a random one has the dimension n, or a random
//             integer in 1..10 if n is not given
//
// Operators:
//           M * E (linear_map), s * E
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/interval/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/emptySet.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/dimension_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class Fullspace;
class Polytope;

/// The empty set of n dimensions.
class EmptySet : public detail::DimensionSet {
  public:
    /// The class id of EmptySet.
    static constexpr ClassId kClassId = ClassId::empty_set;


    // Construction --------------------------------------------------------------------------------

    /// The empty set of n >= 0 dimensions.
    explicit EmptySet(int64_t n);


    // Conversions ---------------------------------------------------------------------------------

    /// The empty polytope of the dimension of the set.
    Polytope polytope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The radius of the smallest ball around the set: 0, the supremum over no point.
    double ball_radius() const;

    /// The complement: the whole space of the dimension.
    Fullspace complement() const;

    /// Whether the set contains S: true exactly if S is empty; tol is checked and relaxes nothing.
    bool contains(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the empty set contains the set S: only the empty set is contained.
    bool contains(const ContSet &S, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(S, tol);
    }

    /// Whether the empty set contains the points p (..., N, n), or one point (n): no point is, so
    /// every flag of the mask (..., N) is 0 (0-d for one point).
    Mask contains(const Tensor &p, Tol tol = std::nullopt) const;

    /// As above, with a method that is checked and changes nothing.
    Mask contains(const Tensor &p, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(p, tol);
    }

    /// The convex hull with S: S itself.
    Set convex_hull(const Set &S) const;

    /// The empty set of n >= 0 dimensions.
    static EmptySet empty(int64_t n);

    /// The empty set of dimension n, given or a random integer in 1..10 taken from rng.
    static EmptySet generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt);

    /// The intersection with any set of the dimension: the empty set.
    EmptySet intersect(const ContSet &S) const;

    /// Whether the set is bounded: always.
    bool is_bounded() const;

    /// Whether S meets the set: never.
    bool is_intersecting(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the empty set intersects the set S, by the method: never.
    bool is_intersecting(const ContSet &S, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(S, tol);
    }

    /// Whether S is the empty set of this dimension; tol is checked and relaxes nothing.
    bool isequal(const ContSet &S, Tol tol = std::nullopt) const;

    /// The empty set in N dimensions; dims are the coordinates of this set's dimensions in the
    /// larger space, 0-based.
    EmptySet lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M * E for a matrix M (..., k, n): the empty set of k dimensions.
    EmptySet linear_map(const Tensor &M) const;

    /// The image under an interval matrix: the empty set.
    EmptySet linear_map(const Interval &M) const;

    /// The image under a number: the empty set.
    EmptySet linear_map(double s) const;

    /// The Minkowski sum with a set, or a translation by a point v (..., n): the empty set.
    EmptySet plus(const ContSet &S) const;

    /// The empty set shifted by a point: the empty set.
    EmptySet plus(const Tensor &v) const;

    /// The empty set in N dimensions, with the checks of lift.
    EmptySet project_high_dim(int64_t N, const std::vector<int64_t> &proj) const;

    /// Whether the set is also a set of the class type: false for "origin", "point", "halfspace",
    /// "hyperplane", ..., true for the others; tol is checked.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The volume: 0.
    double volume() const;

  protected:
    // Implementation of detail::DimensionSet ------------------------------------------------------

    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    // no points of any type
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override;
    Tensor rand_point_all_impl() const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Tensor volume_impl(const std::string &, int) const override {
        return volume_number_impl(volume());
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set translate_impl(const Tensor &v) const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Tensor norm_impl(Tensor::Norm type, const std::string &method) const override;
};


// Operators ---------------------------------------------------------------------------------------

// The empty set scaled by a number.
EmptySet operator*(double s, const EmptySet &E);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
