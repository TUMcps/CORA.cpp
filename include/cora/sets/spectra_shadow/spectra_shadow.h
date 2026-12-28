// spectra_shadow - spectrahedral shadows: images of the solutions of a matrix inequality
//
//           S = { c + G' beta | A_0 + beta_1 A_1 + ... + beta_m A_m is positive semidefinite }
//
// with symmetric matrices A_j (k, k). All zonotopes, polytopes, ellipsoids and capsules are such
// sets, and so are their sums, products, intersections, hulls and images, which are computed
// exactly on the matrices. What needs the points of the set, its bounds or a test, is a
// semidefinite program; there is no solver for it here, and these operations raise
// Error::not_supported.
//
// Syntax:
//           SpectraShadow S(A);
//           SpectraShadow S(A, c);
//           SpectraShadow S(A, c, G);
//           SpectraShadow S = SpectraShadow::from_existential(B, C);
//           SpectraShadow S(set);
//
// Inputs:
//           A - the symmetric matrices A_0, ..., A_m, (m + 1, k, k)
//           c - the center (n); optional, default: 0
//           G - the generators (m, n), one per row; optional, default: the identity
//           B - the symmetric matrices B_0, ..., B_n of the points, (n + 1, k, k)
//           C - the symmetric matrices of the other variables, (p, k, k); (0, k, k) for none
//           set - an Interval, Zonotope, ConZonotope, ZonoBundle, Polytope, Ellipsoid or Capsule
//
// Outputs:
//           S - the set
//
// See also: con_zonotope.h, ellipsoid.h
//
// References:
//    [1] T. Netzer. "Spectrahedra and their shadows", Habilitation, University of Leipzig, 2011.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/spectraShadow.m
// CORA: contSet/@spectraShadow/dim.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class Capsule;
class ConZonotope;
class Ellipsoid;
class Interval;
class Polytope;
class ZonoBundle;
class Zonotope;

/// A spectrahedral shadow: the image of the solutions beta of a linear matrix inequality.
class SpectraShadow : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_; ///< the symmetric matrices A_0, ..., A_m, (m + 1, k, k)
    Tensor c_; ///< the center (n)
    Tensor G_; ///< the generators (m, n), one per row

  public:
    /// The class id of SpectraShadow.
    static constexpr ClassId kClassId = ClassId::spectra_shadow;


    // Construction --------------------------------------------------------------------------------

    /// The set of the matrices A (m + 1, k, k), the center c (n) and the generators G (m, n); a
    /// spectrahedron without c and G, whose points are the solutions themselves.
    explicit SpectraShadow(Tensor A, const std::optional<Tensor> &c = std::nullopt,
                           const std::optional<Tensor> &G = std::nullopt);

    /// The set of the points x for which some y makes B_0 + sum x_i B_i + sum y_j C_j positive
    /// semidefinite; B (n + 1, k, k), C (p, k, k).
    static SpectraShadow from_existential(const Tensor &B, const Tensor &C);


    // Basic ---------------------------------------------------------------------------------------

    /// The matrices A_0, ..., A_m, (m + 1, k, k).
    const Tensor &A() const noexcept { return A_; }

    /// The center c (n), a point of the space, not always of the set.
    const Tensor &c() const noexcept { return c_; }

    /// The generators G (m, n), one per row.
    const Tensor &generators() const noexcept { return G_; }

    /// The number of variables m of the matrix inequality.
    int64_t num_generators() const { return G_.size(0); }


    // Conversions ---------------------------------------------------------------------------------

    /// The set of an interval: that of its zonotope, or of its polytope if it has no bounds on a
    /// side.
    explicit SpectraShadow(const Interval &I);

    /// The set of a zonotope: two rows per factor.
    explicit SpectraShadow(const Zonotope &Z);

    /// The set of a constrained zonotope: two rows per factor and per constraint.
    explicit SpectraShadow(const ConZonotope &Z);

    /// The set of a zonotope bundle: the intersection of its zonotopes.
    explicit SpectraShadow(const ZonoBundle &B);

    /// The set of a polytope: a row per halfspace, two per equality.
    explicit SpectraShadow(const Polytope &P);

    /// The set of an ellipsoid, also of one without volume: its Schur complement.
    explicit SpectraShadow(const Ellipsoid &E);

    /// The set of a capsule: its segment plus its ball.
    explicit SpectraShadow(const Capsule &C);

    /// Refused: the enclosing polytope needs the support function in many directions.
    Polytope polytope() const;

    /// Refused: the enclosing zonotope needs the bounds of the variables; the other conversions
    /// start from it.
    Zonotope zonotope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The Cartesian product.
    SpectraShadow cart_prod(const SpectraShadow &S) const;

    /// The convex hull of the union, exact for unbounded and empty sets too.
    SpectraShadow convex_hull(const SpectraShadow &S) const;

    /// The empty set of dimension n.
    static SpectraShadow empty(int64_t n);

    /// The whole space of dimension n.
    static SpectraShadow inf(int64_t n);

    using ContSet::enclose;
    /// The convex hull of this set and S.
    SpectraShadow enclose(const SpectraShadow &S) const;

    /// The convex hull of this set and M S + V.
    SpectraShadow enclose(const Tensor &M, const SpectraShadow &V) const;

    /// The matrices B (n + 1, l, l) and C (m, l, l) of from_existential for this set, l = k + 2 n.
    std::pair<Tensor, Tensor> existential() const;

    /// A random set: an image of the sum of a random ellipsoid and a random polytope.
    static SpectraShadow generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                         const std::optional<Tensor> &center = std::nullopt,
                                         std::optional<int64_t> nr_generators = std::nullopt,
                                         const std::string &distribution = "uniform",
                                         bool is_bounded = true, bool is_degenerate = false);

    /// The intersection.
    SpectraShadow intersect(const SpectraShadow &S) const;

    /// M S for a matrix M (k, n).
    SpectraShadow linear_map(const Tensor &M) const;

    /// The Minkowski sum.
    SpectraShadow plus(const SpectraShadow &S) const;

    /// The set moved by the vector v (n).
    SpectraShadow plus(const Tensor &v) const;

    /// The convex hull of the union, as the union itself is not convex.
    SpectraShadow unite(const SpectraShadow &S) const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    int64_t dim_impl() const override { return c_.size(0); }
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;
    bool representsa_impl(const std::string &type, Tol tol) const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set translate_impl(const Tensor &v) const override;
    Set enclose_impl(const ContSet &S2) const override;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
