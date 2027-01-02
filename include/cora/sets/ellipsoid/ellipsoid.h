// ellipsoid - the class of ellipsoids
//
//           E = {x | (x - q)' Q^+ (x - q) <= 1}
//
// The center q is (batch..., n) and the shape matrix Q (batch..., n, n), symmetric and positive
// semidefinite; Q singular is degenerate, Q = 0 a point. Points are (..., n), one per row, scalar
// results (batch...). The empty ellipsoid keeps n, flagged in empty_mask(). Immutable. The
// tolerance of the object relaxes the symmetry and rank decisions of its operations.
//
// Syntax:
//           Ellipsoid E(Q);
//           Ellipsoid E(Q, tol);
//           Ellipsoid E(q, Q);
//           Ellipsoid E(q, Q, tol);
//           Ellipsoid E(I);
//           Ellipsoid E(Z);
//           Ellipsoid E(P);
//           Ellipsoid E(C);
//           Ellipsoid E(poly);
//           Ellipsoid E = Ellipsoid::empty(n);
//           Ellipsoid E = Ellipsoid::origin(n);
//
// Inputs:
//           q - center (batch..., n), finite; default 0
//           Q - shape matrix (batch..., n, n), finite, symmetric and positive semidefinite up to
//             tol
//           tol - bound of the asymmetry and of the negative eigenvalues of Q; optional, default:
//             the repository tolerance
//           I - an interval of dimension n, with a method: conversions.cpp
//           Z - a zonotope of dimension n, with a method: conversions.cpp
//           P - a bounded polytope of dimension n, with a method: conversions.cpp
//           C - a capsule of dimension n, with a method: conversions.cpp
//           poly - a polynomial zonotope of dimension n
//           n - the dimension
//
// Outputs:
//           E - the ellipsoid with center q and shape matrix Q; the one that contains I, Z or P, or
//             the one of C; the empty ellipsoid; the point ellipsoid {0}
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/zonotope/zonotope.h
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@ellipsoid/ellipsoid.m
// CORA: contSet/@ellipsoid/dim.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {


class Polytope;
class Capsule;
class ConZonotope;
class PolyZonotope;
class ZonoBundle;
class ConPolyZono;
class LevelSet;
class Polygon;
class SpectraShadow;

/// The ellipsoid {x | (x - q)' Q^-1 (x - q) <= 1} of a center q and a shape matrix Q.
class Ellipsoid : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor Q_;   ///< the shape matrix (batch..., n, n), symmetric and positive semidefinite
    Tensor q_;   ///< the center (batch..., n)
    double tol_; ///< the tolerance of the object for the symmetry and rank decisions

  public:
    /// The class id of Ellipsoid.
    static constexpr ClassId kClassId = ClassId::ellipsoid;

    /// The matrices V and bar_V of the measurement model of the method of Liu (2016) for
    /// intersect_strip: V the covariance of the measurement noise (m, m), bar_V its scaling (m, m).
    struct StripMeasurement {
        /// The factor V of the shape matrix, Q = V V'.
        Tensor V;
        /// The factor bar V of the shape matrix, for the bounds of a sum.
        Tensor bar_V;
    };

    /// The ellipsoid and the level sigma_sq that intersect_strip returns.
    using StripResult = std::pair<Ellipsoid, double>;


    // Construction --------------------------------------------------------------------------------

    /// The ellipsoid of the center q (..., n) and the shape matrix Q (..., n, n), the center first
    /// as in every set (the center 0 without q). tol bounds the asymmetry of Q and
    /// its negative eigenvalues, and later the rank decisions; default: the repository tolerance.
    explicit Ellipsoid(const Tensor &Q, Tol tol = std::nullopt);

    /// The ellipsoid of the center q and the shape matrix Q, with tolerance tol.
    Ellipsoid(Tensor q, Tensor Q, Tol tol = std::nullopt);


    // Basic ---------------------------------------------------------------------------------------

    /// The stored shape matrix Q, center q and tolerance.
    const Tensor &Q() const noexcept { return Q_; }

    /// The center q (batch..., n).
    const Tensor &q() const noexcept { return q_; }

    /// The tolerance of the shape matrix.
    double tol() const noexcept { return tol_; }

    /// Whether the ellipsoid is empty.
    bool is_empty() const { return empty_.all(); }


    // Conversions ---------------------------------------------------------------------------------

    /// The ellipsoid of Interval::ellipsoid: "outer" holds the interval, radii widened to 5e-3,
    /// "inner" lies in it.
    explicit Ellipsoid(const Interval &I, const std::string &method = "outer");

    /// The ellipsoid of Zonotope::ellipsoid: the outer methods hold the zonotope, the inner ones
    /// lie in it.
    explicit Ellipsoid(const Zonotope &Z, const std::string &method = "outer:norm_bnd");

    /// The ellipsoid of PolyZonotope::ellipsoid, which contains the set: method "bernstein"
    /// (default), "bnb", "bnbAdv", "interval" or "split" bounds its quadratic form.
    explicit Ellipsoid(const PolyZonotope &poly, const std::string &method = "bernstein");

    /// The ellipsoid of a polytope, as the member of that class: method "outer" (default),
    /// "outer:min-vol" or "inner".
    explicit Ellipsoid(const Polytope &P, const std::string &method = "outer");

    /// The ellipsoid that holds or lies in a capsule, by the method.
    explicit Ellipsoid(const Capsule &C, const std::string &method = "exact");

    /// The constrained polynomial zonotope of the ellipsoid, which holds it. Not a batch.
    ConPolyZono con_poly_zono() const;

    /// The level set {x | (x - q)' Q^-1 (x - q) <= 1} of a full-dimensional ellipsoid: exact.
    LevelSet level_set() const;

    /// A polynomial zonotope (Taylor models of order 10 of the spherical coordinates) that holds
    /// the ellipsoid. Not a batch.
    PolyZonotope poly_zonotope() const;

    /// A polygon (the hull of N points of the boundary, default 1000) inside a planar ellipsoid.
    Polygon polygon(int64_t N = 1000) const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;

    /// A zonotope that holds the ellipsoid or lies in it: a parallelotope ("outer:box",
    /// "inner:box") or number_of_generators (default: the rank) directions spread over the sphere
    /// and scaled by the norm ("outer:norm", "inner:norm") or a bound of it ("inner:norm_bnd").
    Zonotope zonotope(const std::string &method = "outer:box",
                      std::optional<int64_t> number_of_generators = std::nullopt) const;


    // Operations ----------------------------------------------------------------------------------

    /// The radius of the ball around the center that encloses the ellipsoid: the largest semi-axis,
    /// (...); 0 for the empty ellipsoid.
    Tensor ball_radius() const;

    /// N points on the boundary (N, n) and the directions they support (N, n), by the equal-area
    /// partition of the sphere of the range of Q. Not a batch.
    std::pair<Tensor, Tensor> boundary(int64_t N) const;

    /// The Cartesian product with an ellipsoid or a point (..., n2), method
    /// "outer": exact for a point, else the ellipsoid of the product of the two interval
    /// enclosures.
    Ellipsoid cart_prod(const Ellipsoid &S, const std::string &method = "outer") const;

    /// The Cartesian product with a point, by the method.
    Ellipsoid cart_prod(const Tensor &p, const std::string &method = "outer") const;

    /// The Cartesian product of a point p (..., n1) with an ellipsoid.
    static Ellipsoid cart_prod(const Tensor &p, const Ellipsoid &E,
                               const std::string &method = "outer");

    /// Whether the ellipsoid contains the points p (..., n), a zonotope or an interval, up to tol
    /// in the norm of the ellipsoid. The points answer a mask, one flag per point. Not a batch.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the ellipsoid contains the zonotope S, by the method.
    bool contains(const Zonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the ellipsoid contains the interval S, by the method.
    bool contains(const Interval &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the ellipsoid contains the ellipsoid S, by the method.
    bool contains(const Ellipsoid &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// An ellipsoid that holds the convex hull of two ellipsoids: unite with method "outer".
    Ellipsoid convex_hull(const Ellipsoid &S) const;

    /// The distance measure to the points p (..., n): (x - q)' Q^-1 (x - q) - 1
    /// as (...), negative inside; along a null direction of Q a deviation counts 1 / tol of the
    /// ellipsoid. Not a batch.
    Tensor distance(const Tensor &p) const;

    /// The least measure against S of the points of this ellipsoid (negative where they meet; 0
    /// for the empty S). One of the two full-dimensional. Not a batch.
    double distance(const Ellipsoid &S) const;

    /// The least distance measure of the points of the polytope P against this ellipsoid; for
    /// a hyperplane the signed Euclidean distance. Not a batch.
    double distance(const Polytope &P) const;

    /// The norm of p (..., n) whose unit ball is the ellipsoid shifted to the origin,
    /// sqrt(|p' Q^+ p|), as (...); Inf outside the range of Q.
    Tensor ellipsoid_norm(const Tensor &p) const;

    /// The empty ellipsoid of n dimensions: flagged in empty_mask(), with
    /// the center 0 (n) and Q = 0 (n, n).
    static Ellipsoid empty(int64_t n);

    /// The ellipsoid of least volume that contains this one and E2, and so their convex hull.
    Ellipsoid enclose(const Ellipsoid &E2) const;

    /// The same for this ellipsoid and the image M Eplus.
    Ellipsoid enclose(const Tensor &M, const Ellipsoid &Eplus) const;

    /// An ellipsoid that contains the points (p, n), one per row: method
    /// "cov" (default) takes the mean as the center and the covariance's axes, scaled to the
    /// farthest point; "min-vol" is the ellipsoid of least volume.
    static Ellipsoid enclose_points(const Tensor &points, const std::string &method = "cov");

    /// A random ellipsoid: dimension (default that of center, else
    /// 1..30), center (default N(0, 1)^n), is_degenerate (Q singular); Q is scaled to entries
    /// below 10.
    static Ellipsoid generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                     const std::optional<Tensor> &center = std::nullopt,
                                     bool is_degenerate = false);

    /// The generators G (..., n, n), one per row as a zonotope's, with G' G = Q: sqrt(D) U' from Q
    /// = U D U'; the empty ellipsoid has none, (0, n).
    Tensor generators() const;

    /// The intersection with a point p (n): the point as an ellipsoid with Q = 0
    /// if the ellipsoid contains it up to the machine epsilon, else the empty ellipsoid.
    Ellipsoid intersect(const Tensor &p) const;

    /// The intersection with an ellipsoid: method "outer" (default), an ellipsoid of least volume
    /// of Kurzhanski's family that holds it, or "inner", the ellipsoid of greatest volume in it. An
    /// ellipsoid that is a point is intersected as such. Not a batch.
    Ellipsoid intersect(const Ellipsoid &S, const std::string &method = "outer") const;

    /// The intersection with all ellipsoids of the list: one after the other ("outer", default), or
    /// the ellipsoid of greatest volume in all of them ("inner"). Not a batch.
    Ellipsoid intersect(const std::vector<Ellipsoid> &list,
                        const std::string &method = "outer") const;

    /// The intersection with a polytope, halfspace by halfspace: an ellipsoid that holds it
    /// ("outer", default) or lies in it ("inner"); a hyperplane cuts exactly. Not a batch.
    Ellipsoid intersect(const Polytope &P, const std::string &method = "outer") const;

    /// An ellipsoid that contains the intersection with the strip ||C x - y||_2 <= phi (Gollamudi
    /// 1996), and the level sigma_sq of the update. Not a batch.
    StripResult intersect_strip(const Tensor &C, double phi, const Tensor &y,
                                double sigma_sq_prev = 0.0) const;

    /// The same for the method of Liu (2016) with the measurement model sys (the fields V and
    /// bar_V); the measurement set is (y - C x)' V^-1 (y - C x) <= 1. The shape is
    /// corrected as above (docs/cora-differences.md).
    // sigma_sq_prev is the level of this ellipsoid: 1 for an ellipsoid as it stands
    StripResult intersect_strip(const Tensor &C, const StripMeasurement &sys, const Tensor &y,
                                double sigma_sq_prev = 1.0) const;

    /// For every row l of L (k, n): whether l is a bad direction of the Minkowski difference
    /// of this ellipsoid and E2. Needs Q positive definite. Not a batch.
    std::vector<bool> is_bad_dir(const Ellipsoid &E2, const Tensor &L) const;

    /// Whether the centered ellipsoid E2 - q2 lies in E - q, up to the tolerance. While answers
    /// are checked (linprog_checked) a true is in addition proved. Not a batch.
    bool is_bigger(const Ellipsoid &E2) const;

    /// Always true: the shape matrix is finite.
    bool is_bounded() const;

    /// Whether the set has an interior (every member of a batch): Q has rank n, singular values
    /// up to tol (default: that of the object) times the largest counting as zero. While answers
    /// are checked (linprog_checked) a true is in addition proved.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the ellipsoid meets the points p (..., n) (a mask, as contains) or an
    /// ellipsoid: exact when one is a point; else by the distance of the two
    /// ellipsoids. Not a batch.
    Mask is_intersecting(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether the ellipsoid intersects each point p, by the method.
    Mask is_intersecting(const Tensor &p, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(p, tol);
    }

    /// Whether the ellipsoid intersects the ellipsoid S.
    bool is_intersecting(const Ellipsoid &S, Tol tol = std::nullopt) const;

    /// Whether the ellipsoid intersects the ellipsoid S, by the method.
    bool is_intersecting(const Ellipsoid &S, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(S, tol);
    }

    /// Whether the ellipsoid may meet the zonotope S: method "approx" (default) bounds the range
    /// of (x - q)' Q^-1 (x - q) over S by intervals, so false is certain and true says nothing;
    /// "exact" is Error::no_exact_alg. tol decides a point ellipsoid. Not a batch.
    bool is_intersecting(const Zonotope &S, const std::string &method = "approx",
                         Tol tol = std::nullopt) const;

    /// Whether the ellipsoid may meet the interval I, by the method, as for a zonotope.
    bool is_intersecting(const Interval &I, const std::string &method = "approx",
                         Tol tol = std::nullopt) const;

    /// Whether the ellipsoid may meet the constrained zonotope S, by the method, as for a
    /// zonotope.
    bool is_intersecting(const ConZonotope &S, const std::string &method = "approx",
                         Tol tol = std::nullopt) const;

    /// Whether the ellipsoid may meet the zonotope bundle S, by the method, as for a zonotope.
    bool is_intersecting(const ZonoBundle &S, const std::string &method = "approx",
                         Tol tol = std::nullopt) const;

    /// Whether the ellipsoid may meet the constrained polynomial zonotope S, by the method, as for
    /// a zonotope.
    bool is_intersecting(const ConPolyZono &S, const std::string &method = "approx",
                         Tol tol = std::nullopt) const;

    /// Whether the ellipsoid may meet the polynomial zonotope S, by the method, as for a
    /// zonotope.
    bool is_intersecting(const PolyZonotope &S, const std::string &method = "approx",
                         Tol tol = std::nullopt) const;

    /// Whether the ellipsoids are equal up to tol: the same shape matrices and centers, or both
    /// empty. tol default: the smaller tolerance of the two ellipsoids.
    bool isequal(const Ellipsoid &S, Tol tol = std::nullopt) const;

    /// Always false: an ellipsoid holds numbers.
    bool isnan() const;

    /// The ellipsoid with its coordinates permuted (N = dim() and dims a
    /// permutation: an ellipsoid is bounded, so new dimensions cannot be added).
    Ellipsoid lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M E for a matrix M (..., m, n): M Q M' (symmetrized) and M q.
    Ellipsoid linear_map(const Tensor &M) const;

    /// For every row l of L (k, n), the ellipsoid that touches the difference with S2 in l:
    /// "outer" holds it, "inner" lies in it. No direction of L may be bad.
    std::vector<Ellipsoid> lmink_diff(const Ellipsoid &S2, const Tensor &L,
                                      const std::string &method = "outer") const;

    /// For every row l of L (k, n), the ellipsoid that touches the sum of the ellipsoids of the
    /// list in l: "outer" holds it, "inner" lies in it.
    static std::vector<Ellipsoid> lplus(const std::vector<Ellipsoid> &list, const Tensor &L,
                                        const std::string &method = "outer");

    /// The Minkowski difference with a vector (..., n): the shift by -v.
    using ContSet::mink_diff;

    /// The ellipsoid shifted by -v, as the Minkowski difference with a point.
    Ellipsoid mink_diff(const Tensor &v) const;

    /// The Minkowski difference with an ellipsoid S2, by the directions L (k, n; none: the
    /// equal-area partition of the sphere): the intersection of the outer ellipsoids of the
    /// directions ("outer"), the one of the first direction ("inner").
    Ellipsoid mink_diff(const Ellipsoid &S2, const std::string &method = "outer",
                        const Tensor &L = Tensor()) const;

    /// The ellipsoid that is the origin of R^n, n >= 1: Q = 0, q = 0.
    static Ellipsoid origin(int64_t n);

    /// The Minkowski sum with a vector (..., n): the shift by v.
    Ellipsoid plus(const Tensor &v) const;

    /// An ellipsoid around the sum with an ellipsoid S: of Halder ("outer:halder") or of the least
    /// volume of its family ("outer"); with directions L (k, n) the intersection of the ellipsoids
    /// lplus of the directions ("outer") or the one of the first ("inner").
    Ellipsoid plus(const Ellipsoid &S, const std::string &method = "outer:halder",
                   const Tensor &L = Tensor()) const;

    /// An ellipsoid around the sum with all ellipsoids of the list, by the method: "outer:halder"
    /// adds one after the other, the others take all at once.
    Ellipsoid plus(const std::vector<Ellipsoid> &list, const std::string &method = "outer:halder",
                   const Tensor &L = Tensor()) const;

    using ContSet::rand_point;

    /// num_samples random points (n, num_samples) of one ellipsoid: "standard" (or "uniform") is
    /// uniform in the volume, "extreme" uniform on the boundary, "gaussian" normal draws inside. A
    /// point repeats its center.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;

    /// Whether the ellipsoid is also a set of the kind `type`: by its dimension, whether it is a
    /// point, and whether it is a ball. tol is a distance (default: exact). Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The semi-axes: the square roots of the i largest eigenvalues of Q, the largest first
    ///, as (..., i); the empty ellipsoid has none, (0).
    Tensor semi_axes(int64_t i = 1) const;

    /// The ellipsoid of least volume that holds both ellipsoids ("outer", default), or this one
    /// ("inner"). An empty operand gives the other. Not a batch.
    Ellipsoid unite(const Ellipsoid &S, const std::string &method = "outer") const;

    /// The union with a point, enclosed by an ellipsoid, by the method.
    Ellipsoid unite(const Tensor &p, const std::string &method = "outer") const;

    /// The union with a bounded polytope, which enters as the ellipsoid around it, by the method.
    Ellipsoid unite(const Polytope &P, const std::string &method = "outer") const;

    /// The union with all ellipsoids of the list, enclosed at once by one of least volume, by the
    /// method.
    Ellipsoid unite(const std::vector<Ellipsoid> &list, const std::string &method = "outer") const;

    /// The volume (...): that of the unit ball times sqrt(det Q); 0 for the empty ellipsoid.
    Tensor volume() const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    // the unchecked forms of the ContSet interface
    int64_t dim_impl() const override { return q_.size(-1); }
    Tensor center_impl() const override;
    Set reduce_impl(int order) const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    Set translate_impl(const Tensor &v) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Tensor norm_impl(Tensor::Norm type, const std::string &method) const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override {
        return rand_point(num_samples, type, rng);
    }
    Set project_impl(const std::vector<int64_t> &dims) const override;
    // the plots take the outline and the surface points
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Tensor volume_impl(const std::string &, int) const override { return volume(); }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;

    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set enclose_impl(const ContSet &S2) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    Tensor rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
