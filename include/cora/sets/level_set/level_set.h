// level_set - the class of level sets defined by expressions of the state
//
//           L = { x in R^n | f_i(x) ~_i 0, i = 1..m },  ~_i in {<=, <, ==}
//
// The functions f_i are expressions of the state (Expr), each with one comparison; all constraints
// must hold. The partial derivatives are formed once, for the contractors and the guard methods. An
// operation that needs the range of f_i over an interval evaluates the expression over it, so the
// range is an enclosure. The set has no interval, center, support function, vertices or random
// points (Error::noops). What is not available is listed in docs/cora-differences.md.
//
// Syntax:
//           LevelSet L(eq, n, ops);
//           LevelSet L(f, n, op);
//           LevelSet L(E);
//           LevelSet L = LevelSet::empty(n);
//           LevelSet L = LevelSet::inf(n);
//
// Inputs:
//           eq - the functions f_i, one expression of the states 0..n-1 each, at least one
//           f - the function f, one expression of the states 0..n-1
//           n - the number of states
//           ops - the comparison of each f_i: CompOp::le (<=), CompOp::lt (<), CompOp::eq (==)
//           op - the comparison of f
//           E - an ellipsoid of dimension n, single, with Q positive definite
//
// Outputs:
//           L - the level set; the empty one (the constraint 1 <= 0); the whole space (the
//             constraint -1 <= 0)
//
// See also: cora/global/expr.h, cora/sets/cont_set/cont_set.h, cora/sets/interval/interval.h

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@levelSet/levelSet.m
// CORA: contSet/@levelSet/dim.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/dimension_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class Ellipsoid;

/// The comparison of a constraint with 0: '<=', '<' or '=='.
enum class CompOp {
    /// The comparison f(x) <= 0.
    le,
    /// The comparison f(x) < 0.
    lt,
    /// The comparison f(x) = 0.
    eq,
};

/// The level set {x | f_i(x) ~_i 0} of symbolic functions and their comparisons.
class LevelSet : public detail::DimensionSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<tensor::Expr> eq_; ///< the functions f_i of the constraints f_i(x) compared with 0
    std::vector<CompOp> ops_;      ///< the comparison of each function: <=, < or ==
    std::vector<std::vector<tensor::Expr>> grad_; ///< grad_[i][j] = d f_i / d x_j

  public:
    /// The class id of LevelSet.
    static constexpr ClassId kClassId = ClassId::level_set;


    // Construction --------------------------------------------------------------------------------

    /// The constraints f_i(x) ops_i 0 of the n states (the variables of Expr, 0-based).
    LevelSet(std::vector<tensor::Expr> eq, int64_t n, std::vector<CompOp> ops);

    /// One constraint f(x) op 0.
    LevelSet(const tensor::Expr &eq, int64_t n, CompOp op);

    /// The level set of an ellipsoid with Q positive definite: Ellipsoid::level_set.
    explicit LevelSet(const Ellipsoid &E);

    /// The empty set of n dimensions: the constraint 1 <= 0.
    static LevelSet empty(int64_t n);

    /// The whole space R^n: the constraint -1 <= 0.
    static LevelSet inf(int64_t n);


    // Basic ---------------------------------------------------------------------------------------

    /// The symbolic functions f_i of the level set.
    const std::vector<tensor::Expr> &equations() const noexcept { return eq_; }

    /// The comparison of each equation.
    const std::vector<CompOp> &comp_ops() const noexcept { return ops_; }

    /// The number of equations.
    int64_t num_equations() const noexcept { return int64_t(eq_.size()); }


    // Operations ----------------------------------------------------------------------------------

    /// The complement of a single constraint with '<' or '<=': -f < 0 or -f <= 0.
    LevelSet complement() const;

    /// Whether each point of points (..., N, n), or the one point (n), satisfies every constraint,
    /// as the box with equal ends; a given tol relaxes the comparisons (unproven). (..., N).
    Mask contains(const Tensor &points, Tol tol = std::nullopt) const;

    /// Whether the level set contains each of the points, by the method.
    Mask contains(const Tensor &points, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(points, tol);
    }

    /// Whether the interval I is in the set by the interval evaluation of f over it: the upper
    /// bound of f_i below 0, for '==' both bounds at 0. Without tol true is certain, false says
    /// nothing; a given tol relaxes the comparisons, which the proof does not cover.
    bool contains(const Interval &I, Tol tol = std::nullopt) const;

    /// Whether the level set contains the interval I, by the method.
    bool contains(const Interval &I, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(I, tol);
    }

    /// A level set that holds the points (N, n), see enclose_points.cpp.
    static LevelSet enclose_points(const Tensor &points, const std::string &method = "multiple",
                                   int order = 4);

    /// The constraints at the points x (..., n), one per row: the values (..., m) .
    Tensor fun_han(const Tensor &x) const;

    /// An interval (m) that holds the values of the constraints over the interval I (n).
    Interval fun_han(const Interval &I) const;

    /// A random level set, see generate_random.cpp.
    static LevelSet generate_random(Rng &rng, std::optional<int64_t> n = std::nullopt,
                                    std::optional<int64_t> nr_equations = std::nullopt,
                                    const std::vector<CompOp> &ops = {CompOp::le, CompOp::lt},
                                    int max_exponent = 3);

    /// The derivative of constraint i with respect to state j.
    const tensor::Expr &gradient(int64_t i, int64_t j) const;

    /// A polynomial zonotope that holds the intersection with S (Kochdumper et al., HSCC 2020):
    /// f == 0 expanded to second order and solved for one state; the interval enclosure of S if
    /// that is no tighter, none if empty. One '==' constraint only (see intersect.cpp).
    std::optional<PolyZonotope> intersect(const PolyZonotope &S) const;

    /// Whether the set may meet S: the interval evaluation of f over the interval enclosure of S.
    /// Without tol false is certain, true says nothing; a given tol relaxes the comparisons.
    bool is_intersecting(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the level set intersects the set S, by the method.
    bool is_intersecting(const ContSet &S, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(S, tol);
    }

    /// Whether the constraints are equal up to tol, see the file isequal.cpp.
    bool isequal(const LevelSet &other, Tol tol = std::nullopt) const;

    /// Whether the set is the kind `type`: "levelSet" always, "probZonotope" never, "emptySet" and
    /// "fullspace" by the interval evaluation of f over R^n, where true is certain and false says
    /// nothing. Other types are Error::not_supported; tol is checked and unused.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The set split into its equality constraints and the others; None for a part without
    /// constraints.
    std::pair<std::optional<LevelSet>, std::optional<LevelSet>> split_equality() const;

    /// The interval I contracted to the points that can satisfy every constraint f_i = 0 (type
    /// "forwardBackward"): all constraints must be '=='. None if the contraction shows that no
    /// point of I satisfies them.
    std::optional<Interval> tighten_domain(const Interval &I,
                                           const std::string &type = "forwardBackward") const;

  protected:
    // Implementation of detail::DimensionSet ------------------------------------------------------

    /// compact's method: "all".
    std::optional<std::vector<std::string>> compact_methods_impl() const override;

    /// compact of the level set.
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;

    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;

    /// The level set without a redundant constraint (compact).
    LevelSet compacted(double tol) const;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
