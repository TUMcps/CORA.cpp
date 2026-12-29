// polytope - the class of polytopes
//
//           P = {x | A x <= b, Ae x = be}  or  P = conv(V)
//
// A polytope is held by its halfspaces (A, b, Ae, be) or by its vertices V, batch first: A is
// (batch..., m, n), V (batch..., p, n). Points are (..., n), N points (..., N, n). Immutable. The
// empty members are flagged in empty_mask(). The other form is computed when asked for
// (constraints, vertices).
//
// A matrix polytope (Polytope::matrix) is the convex hull of vertex matrices (r, c). It holds them
// stacked column by column, as vectors of dimension r c, so every operation of a polytope acts on
// the stacked matrices and returns a vector polytope. linear_map, matmul, plus, compact("V") and
// interval_matrix are the matrix operations; its exponential and powers are in linear_sys/mat_exp.
//
// Syntax:
//           Polytope P(V);
//           Polytope A = Polytope::matrix(W);
//           Polytope P(A, b);
//           Polytope P(A, b, Ae, be);
//           Polytope P = Polytope::equalities(Ae, be);
//           Polytope P(I);
//           Polytope P(E);
//           Polytope P(F);
//           Polytope P(Z);
//           Polytope P(cz);
//           Polytope P(bundle);
//           Polytope P(C);
//           Polytope P(poly);
//           Polytope P = Polytope::empty(n);
//           Polytope P = Polytope::inf(n);
//           Polytope P = Polytope::origin(n);
//
// Inputs:
//           V - vertices (batch..., p, n), one per row, p = 0 for none; finite unless n = 1
//           W - vertex matrices (batch..., p, r, c), finite
//           A - inequality matrix (batch..., m, n)
//           b - inequality offset (batch..., m)
//           Ae - equality matrix (batch..., k, n)
//           be - equality offset (batch..., k)
//           I - an interval of dimension n
//           E - the empty set of dimension n
//           F - the whole space of dimension n
//           Z - a zonotope of dimension n
//           cz - a constrained zonotope of dimension n
//           bundle - a zonotope bundle of dimension n
//           C - a capsule of dimension n; with a method: conversions.cpp
//           poly - a polynomial zonotope of dimension n
//           n - the dimension
//
// Outputs:
//           P - the polytope of the vertices V, or of the rows A x <= b and Ae x = be (no rows is
//             R^n); the one of the other set; the empty set; R^n; the set {0}
//           A - the matrix polytope of the vertex matrices W
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@polytope/polytope.m
// CORA: matrixSet/@matPolytope/matPolytope.m
// CORA: contSet/@interval/polytope.m
// CORA: contSet/@emptySet/polytope.m
// CORA: contSet/@fullspace/polytope.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_mask.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class ConPolyZono;
class ConZonotope;
class EmptySet;
class Fullspace;
class LevelSet;

class Capsule;
class PolyZonotope;
class SpectraShadow;

/// The polytope {x | A x <= b, Ae x = be} in halfspace form, or conv(V) in vertex form.
class Polytope : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_;  ///< the inequality rows A x <= b, A (..., m, n); undefined for a vertex polytope
    Tensor b_;  ///< the offsets b (..., m)
    Tensor Ae_; ///< the equality rows Ae x = be, Ae (..., k, n)
    Tensor be_; ///< the equality offsets be (..., k)
    Tensor V_;  ///< the vertices (..., p, n), one per row; undefined for a halfspace polytope
    int64_t elem_rank_ = 1; ///< the element dims: 1 a polytope of vectors, 2 of matrices
    int64_t rows_ = 0;      ///< the rows of the vertex matrices; 0 for a polytope of vectors

  public:
    /// The class id of Polytope.
    static constexpr ClassId kClassId = ClassId::polytope;

    /// The halfspace form of a polytope, computed from the vertices if need be.
    struct Constraints {
        /// The inequality matrix A (m, n).
        Tensor A;
        /// The inequality offset b (m).
        Tensor b;
        /// The equality matrix Ae (k, n).
        Tensor Ae;
        /// The equality offset be (k).
        Tensor be;
    };

    /// The programs of one polytope in halfspace form in the box lb <= x <= ub (n entries each,
    /// kept as bounds), prepared on the host for many costs. "Proved" below holds while they are
    /// checked (linprog_checked: by default on lean), else the answers are the solver's.
    class LinearPrograms {
      public:
        /// The linear programs of the polytope with the lower and upper bounds lb and ub.
        LinearPrograms(const Polytope &P, std::vector<double> lb, std::vector<double> ub);

        /// Whether no point of the set is proved to lie in the box (a Farkas certificate; never
        /// without rows).
        bool is_empty() const;

        /// Proved bounds of the least and the largest value of f'x (two programs that share phase
        /// 1), +-Inf where none is proved; none if the set is proved to miss the box.
        std::optional<std::pair<double, double>> range(const std::vector<double> &f) const;

        /// A bound of the largest value of f'x and a point near the maximizer.
        struct Maximum {
            /// At least the largest value (+Inf where no bound is proved).
            double value;
            /// The maximizer if it holds exactly, else the solver's point (NaN if it has none).
            std::vector<double> x;
        };

        /// The maximum of f' x over the polytope, or nothing if it is proved empty.
        std::optional<Maximum> maximum(const std::vector<double> &f) const;

        /// Proved bounds of the least and the largest value of every coordinate (2 n programs that
        /// share phase 1), +-Inf where none is proved, NaN if the set is proved empty.
        std::pair<std::vector<double>, std::vector<double>> bounds() const;

        /// The center of the largest ball in the set and the box (the
        /// finite sides of the box as rows after the halfspaces, lower sides first); none if
        /// the set is empty, NaN if the radius has no bound.
        std::optional<std::vector<double>> chebyshev_center() const;

        /// The program without a cost: the rows (row-major) and the box.
        const LinProg &program() const noexcept { return lp_; }

      private:
        LinProg lp_;
    };


    // Construction --------------------------------------------------------------------------------

    /// The convex hull of the vertices V (..., p, n), one per row; none (p = 0) is the empty
    /// set. The vertices must not be NaN, and finite unless n = 1. In one dimension only the
    /// smallest and the largest are kept (CORA: one if they agree).
    explicit Polytope(Tensor V);

    /// {x | A x <= b}, and with the second form also {x | Ae x = be}: A (..., m, n), b (..., m),
    /// Ae (..., k, n), be (..., k). A row with the offset +Inf holds everywhere and is dropped
    /// (not in a batch); an offset -Inf (or an equality offset +-Inf) makes the set empty.
    Polytope(const Tensor &A, Tensor b);

    /// The polytope A x <= b, Ae x = be of the given matrices and offsets.
    Polytope(Tensor A, Tensor b, Tensor Ae, Tensor be);

    /// {x | Ae x = be} without inequalities (Ae (..., k, n), be (..., k)), e.g. the factor
    /// polytope of a constrained zonotope; the offsets must be finite (an input check). A batch is
    /// fine.
    static Polytope equalities(Tensor Ae, Tensor be);

    /// The matrix polytope conv(W_1, ..., W_p) of the vertex matrices W (batch..., p, r, c).
    static Polytope matrix(const Tensor &W);


    // Basic ---------------------------------------------------------------------------------------

    /// Whether the halfspace form (A, b, Ae, be) or the vertex form V is held.
    bool is_h_rep() const noexcept { return A_.defined(); }

    /// Whether the polytope is stored by its vertices.
    bool is_v_rep() const noexcept { return V_.defined(); }

    /// The halfspace form; Error::special_error if only the vertices are held (use constraints).
    const Tensor &A() const;

    /// The inequality offset b (m).
    const Tensor &b() const;

    /// The equality matrix Ae.
    const Tensor &Ae() const;

    /// The equality offset be.
    const Tensor &be() const;

    /// The rank of the elements: 1 a polytope of vectors, 2 a matrix polytope.
    int64_t elem_rank() const noexcept { return elem_rank_; }


    // Conversions ---------------------------------------------------------------------------------

    /// An interval as a polytope: the rows x <= sup and -x <= -inf of the bounded sides.
    /// An interval of matrix bounds or without a point is refused.
    explicit Polytope(const Interval &I);

    /// The empty set as a polytope: the same as empty(n).
    explicit Polytope(const EmptySet &E);

    /// The whole space as a polytope: the same as inf(n).
    explicit Polytope(const Fullspace &F);

    /// The polytope that holds a polynomial zonotope.
    explicit Polytope(const PolyZonotope &poly);

    /// The polytope of another set class, as the member of that class; of a zonotope by the method
    /// "exact", "outer:tight" or "outer:volume".
    explicit Polytope(const Zonotope &Z, const std::string &method = "exact");

    /// The polytope of a constrained zonotope.
    explicit Polytope(const ConZonotope &cz);

    /// The polytope of a zonotope bundle.
    explicit Polytope(const ZonoBundle &bundle);

    /// The polytope of a capsule, by the method.
    explicit Polytope(const Capsule &C, const std::string &method = "exact");

    /// The same set as a constrained polynomial zonotope: that of con_zonotope(). Not a batch.
    ConPolyZono con_poly_zono() const;

    /// The constrained zonotope of the set:
    /// "exact:supportFunc" (default) or "exact:vertices". An unbounded set is
    /// Error::special_error.
    ConZonotope con_zonotope(const std::string &method = "exact:supportFunc",
                             const std::optional<Interval> &box = std::nullopt) const;

    /// An ellipsoid for the bounded set: "outer" (default) the covariance ellipsoid of the
    /// vertices, "outer:min-vol" the one of least volume around them, "inner" the one of greatest
    /// volume inside. Not a batch.
    Ellipsoid ellipsoid(const std::string &method = "outer") const;

    /// The same set as a level set of its rows (two for an equality row). Not a batch.
    LevelSet level_set() const;

    /// The same bounded set as a polynomial zonotope: the hull of its vertices, formed pair by
    /// pair. The empty set is Error::empty_set. Not a batch.
    PolyZonotope poly_zonotope() const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;

    /// The bundle of the strips along the rows of the bounded set. Not a batch.
    ZonoBundle zono_bundle() const;

    /// A zonotope around the bounded set: "outer" (default) is the box around the set in the axes
    /// of the covariance ellipsoid of the vertices, "inner"
    /// and "exact" are Error::not_supported. Not a batch.
    Zonotope zonotope(const std::string &method = "outer") const;


    // Operations ----------------------------------------------------------------------------------

    /// The smallest box around the polytope as a polytope of its 2n axis-aligned rows;
    /// R^n for R^n, the empty set for the empty set.
    Polytope box() const;

    /// The Cartesian product with a polytope, an interval or a point (n2), exact: halfspaces on the
    /// block diagonal, or all pairs of vertices if both are in vertex form. R^n times a point is
    /// not R^(n+n2): the point's equalities are rows. A mixed pair converts the vertex form.
    Polytope cart_prod(const Polytope &P2) const;

    /// The Cartesian product with an interval.
    Polytope cart_prod(const Interval &I) const;

    /// The Cartesian product with a point.
    Polytope cart_prod(const Tensor &p) const;

    /// The Cartesian product of a point p (n1) with a polytope.
    static Polytope cart_prod(const Tensor &p, const Polytope &P);

    /// The center: "chebyshev" (default), the center of the largest ball, or "avg", the mean of
    /// the extreme vertices, a point (n). R^n gives the origin, the empty set NaN. Not a batch.
    using ContSet::center;

    /// The center of the polytope, by the method.
    Tensor center(const std::string &method) const;

    /// The set without redundancy, with the tolerance tol for "is zero" and "is
    /// aligned"; method "all" (default, no method), "A", "Ae", "aligned", "zeros", "AtoAe" or "V".
    /// Not a batch.
    Polytope compact(const std::optional<std::string> &method = std::nullopt,
                     Tol tol = std::nullopt) const;

    /// The complement: one inequality gives the opposite one shifted by eps, the empty
    /// set R^n and R^n the empty set; anything else is Error::not_supported.
    Polytope complement() const;

    /// The held halfspaces, or those computed from the vertices (the affine
    /// hull as equalities, the facets of the hull as unit-normal inequalities). Not a batch.
    Constraints constraints() const;

    /// Whether the set contains each point of p (..., N, n), or the one point (n): a mask (..., N);
    /// method "exact" (default), "exact:venum" or "exact:polymax"; tol default 0. Not a batch.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the polytope contains the set S, by the method: exactly, or within the tol given.
    bool contains(const ContSet &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// The convex hull with a polytope, an interval or a point (n), as a vertex
    /// polytope of the extreme vertices. The hull with R^n is R^n. Not a batch.
    Polytope convex_hull(const Polytope &P2) const;

    /// The convex hull with an interval.
    Polytope convex_hull(const Interval &I) const;

    /// The convex hull with a point.
    Polytope convex_hull(const Tensor &p) const;

    /// The shape of one element: (n) for vectors, (r, c) for matrices.
    Shape elem_shape() const;

    using ContSet::dim;

    /// The rows (rc = 1) or the columns (rc = 2) of the elements; a vector is a column (n, 1).
    int64_t dim(int rc) const;

    /// The Euclidean distance to a polytope, or of each point (..., n) to the set, shape (...):
    /// Inf for the empty set, 0 for a set that meets. Not a batch.
    double distance(const Polytope &S) const;

    /// The distance of each point from the polytope.
    Tensor distance(const Tensor &points) const;

    /// The empty set of n dimensions: flagged in empty_mask(), with the
    /// row 0 <= -1 (none for n = 0) and no vertices (0, n).
    static Polytope empty(int64_t n);

    /// The convex hull of this set and P2.
    Polytope enclose(const Polytope &P2) const;

    /// The hull of P and M P + Pplus needs the image and the sum of
    /// polytopes: Error::not_supported until they are ported.
    Polytope enclose(const Tensor &M, const Polytope &Pplus) const;

    /// The convex hull of the points (N, n), one per row, as a vertex polytope of the extreme ones
    /// in their order (a degenerate cloud is reduced to its affine hull
    /// first). Not a batch.
    static Polytope enclose_points(const Tensor &points);

    /// A random polytope of dimension n (default 1..10) with the options:
    /// `nr_constraints` (default about 2.5 n), `is_degenerate` (default false: no interior) and
    /// `is_bounded` (default true). Inconsistent options are refused.
    static Polytope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                    std::optional<int64_t> nr_constraints = std::nullopt,
                                    std::optional<bool> is_degenerate = std::nullopt,
                                    std::optional<bool> is_bounded = std::nullopt);

    /// The rows of a hull weight w in [-1, 1]:
    /// A x <= b (1 + w) / 2 as [A, 0_k, -b/2] <= b/2 (left) and A y <= b (1 - w) / 2 as
    /// [0_k, A, b/2] <= b/2 (right); equalities stay equalities.
    Polytope half_scaled_left(int64_t k) const;

    /// The polytope scaled by one half from the right, with k extra dimensions.
    Polytope half_scaled_right(int64_t k) const;

    /// The Hausdorff distance to a polytope, an interval or the points (N, n):
    /// the largest distance of a vertex of one set to the other, by quadratic programs. Not a
    /// batch.
    double hausdorff_distance(const Polytope &P2) const;

    /// The Hausdorff distance to an interval.
    double hausdorff_distance(const Interval &I) const;

    /// The Hausdorff distance to the points.
    double hausdorff_distance(const Tensor &points) const;

    /// R^n: no constraints. CORA also stores the 2^n vertices at infinity
    /// for n <= 8; vertices are not ported, so none are held here.
    static Polytope inf(int64_t n);

    /// The intersection with a polytope, an interval or a point (n): the rows of both
    /// stack, exactly, as halfspaces; a point gives itself if it is contained, else the empty set.
    /// R^n is neutral. A polytope in vertex form is converted by constraints (not a batch).
    Polytope intersect(const Polytope &S) const;

    /// The intersection with an interval.
    Polytope intersect(const Interval &I) const;

    /// The intersection with a point, as a polytope.
    Polytope intersect(const Tensor &p, Tol tol = std::nullopt) const;

    /// The interval matrix around a matrix polytope; interval() bounds the stacked entries.
    Interval interval_matrix() const;

    /// Whether the set has a nonempty interior, numerically within tol. While answers are
    /// checked (linprog_checked) a true is in addition proved. Not a batch.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the polytope lies in a lower-dimensional subspace, and a basis of the span if so.
    std::pair<bool, Tensor> is_full_dim_subspace(Tol tol = std::nullopt) const;

    /// Whether the set meets a polytope, an interval, a zonotope, a constrained zonotope, a bundle
    /// or points (..., n): method "exact" (default; a linear program) or "approx" (support
    /// functions along the rows; not for a polytope). Not a batch.
    bool is_intersecting(const Polytope &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the polytope intersects the interval I, by the method.
    bool is_intersecting(const Interval &I, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the polytope intersects the zonotope Z, by the method.
    bool is_intersecting(const Zonotope &Z, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the polytope intersects the constrained zonotope S, by the method.
    bool is_intersecting(const ConZonotope &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the polytope intersects the zonotope bundle S, by the method.
    bool is_intersecting(const ZonoBundle &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the polytope intersects each point p (..., n), by the method: a flag per point.
    Mask is_intersecting(const Tensor &p, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set equals a polytope, a point (n) or another set: by the
    /// rows, by the vertices or by containment both ways. tol default: the repository's. Not a
    /// batch.
    bool isequal(const Polytope &S, Tol tol = std::nullopt) const;

    /// Whether the polytope equals the set S.
    bool isequal(const ContSet &S, Tol tol = std::nullopt) const;

    /// Whether the polytope equals the point p.
    bool isequal(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether this set is contained in S: S contains the set, up to tol.
    bool less_equal(const ContSet &S, Tol tol = std::nullopt) const;

    /// The set in N dimensions with coordinate j at position dims[j] (default: 0, ..., n - 1, the
    /// new ones after the old): the rows keep their columns, the others are free, and the empty
    /// members stay empty. Halfspace form only (N = n permutes vertices). project_high_dim: zeros.
    Polytope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The set in N dimensions with the coordinates where they are, the new ones after the old.
    Polytope lift(int64_t N) const;

    /// M P for a matrix M (..., m, n): exact; vertices map, halfspaces by the
    /// inverse of a square M or the singular value decomposition of a wide or tall one. The zero
    /// matrix gives the origin.
    Polytope linear_map(const Tensor &M) const;

    /// [M] P for an interval matrix ((m, n) bounds) and a bounded P, an enclosure: the image under
    /// the center of [M] plus the box of its radius times P.
    Polytope linear_map(const Interval &M) const;

    /// The product of two matrix polytopes: the hull of the products of a vertex of each, those of
    /// the second varying fastest. The products of the members lie in it.
    Polytope matmul(const Polytope &Q) const;

    /// The product X M of every matrix X of a matrix polytope with M (..., c, k): exact.
    Polytope matmul_right(const Tensor &M) const;

    /// The programs of the set in the box (what a constrained zonotope asks of its factors).
    LinearPrograms linear_programs(std::vector<double> lb, std::vector<double> ub) const;

    /// The vertices of a polytope as a matrix polytope of column matrices (n, 1). Not a batch.
    Polytope mat_polytope() const;

    /// The matrix zonotope that holds a matrix polytope: enclose_points of the stacked vertices,
    /// without its zero generators. Not a batch.
    Zonotope mat_zonotope() const;

    /// The Minkowski difference {x | x + S in this set} (through
    /// ContSet::mink_diff) of a set with a support function: method "exact" (default;
    /// the offsets of the rows lowered by the support function of S) or "exact:vertices".
    using ContSet::mink_diff;

    /// The Minkowski difference with a point p.
    Polytope mink_diff(const Tensor &p) const;

    /// The set shifted by -v.
    using ContSet::minus;

    /// The polytope shifted by -v.
    Polytope minus(const Tensor &v) const;

    /// The same set with the rows scaled: type "b" (default; the
    /// offsets to +-1, equalities to 1), "A" (unit-length rows), "be" and "Ae" for the equalities
    /// only. Halfspace form only.
    Polytope normalize_constraints(const std::string &type = "b") const;

    /// The origin {0} in n >= 1 dimensions: one vertex, no halfspaces
    /// (CORA also stores the simplex x >= 0, sum x <= 0 that holds only the origin).
    static Polytope origin(int64_t n);

    /// The Minkowski sum with a polytope, an interval or a vector v (..., n): exact; R^n
    /// absorbs, the empty set annihilates, the sum of two halfspace sets is the projection of their
    /// block product, of two vertex sets all pairs of vertices.
    Polytope plus(const Polytope &S) const;

    /// The sum with an interval, as a polytope.
    Polytope plus(const Interval &I) const;

    /// The polytope shifted by the point v.
    Polytope plus(const Tensor &v) const;

    /// The set without the other coordinates (the dimensions `dims`, 0-based, in that order):
    /// vertices by selection, halfspaces by Fourier-Motzkin elimination. Not a batch for
    /// halfspaces.
    Polytope project(const std::vector<int64_t> &dims) const;

    /// The polytope in N dimensions with its coordinates at the positions dims.
    Polytope project_high_dim(int64_t N, const std::vector<int64_t> &dims) const;

    /// N random points (n, N) of the set: "standard" (default; a random convex
    /// combination of extreme points), "extreme", "gaussian", or a walk that is uniform in the set:
    /// "uniform" (the billiard walk), "uniform:hitAndRun", "uniform:ballWalk". Not a batch.
    using ContSet::rand_point;

    /// num_samples random points of the polytope as rows, of the given type.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;

    /// An enclosure by 2 * order * n random supporting halfspaces,
    /// directions drawn with rng. Not a batch.
    using ContSet::reduce;

    /// The polytope with fewer constraints than order times n, by the method.
    Polytope reduce(int order, const std::string &method, Rng *rng = nullptr) const;

    /// One halfspace that encloses (type "outer", default) or lies inside ("inner") the set over
    /// the interval dom: the average of the normalized rows against the
    /// offsets over dom.
    Polytope reduce_over_domain(const Interval &dom, const std::string &type = "outer") const;

    /// Whether the set is also a set of the CORA type ("origin", "point", "interval", "hyperplane",
    /// "halfspace", "emptySet", "fullspace", "conZonotope", ...); the converted set is not
    /// returned. "zonotope" and "parallelotope" are Error::not_supported, as in CORA. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// Whether the polytope holds no constraint and no vertex: R^n in halfspace form, or a set
    /// without vertices. This reads the data, it does not test the set.
    bool is_empty_object() const;

    /// {y | mid + diag(rad) y in P} for mid, rad (..., n): the rows
    /// A diag(rad) (scale_cols) and the offsets b - A mid.
    Polytope rescale_cols(const Tensor &mid, const Tensor &rad) const;

    /// {y | diag(d) y in P} for d (..., n): column j of every row times d_j, the offsets kept.
    Polytope scale_cols(const Tensor &d) const;

    /// The set in the coordinates cols: column cols[l] of every row is
    /// column l, the others go (the section at 0 if cols holds each position once).
    Polytope select_cols(const std::vector<int64_t> &cols) const;

    /// The inequality rows `rows` and the equality rows `eq_rows`, in that order; the
    /// empty-set flag stays if every row is kept.
    Polytope select_rows(const std::vector<int64_t> &rows,
                         const std::vector<int64_t> &eq_rows) const;

    /// The pieces of the set difference this \ S: polytopes whose union is the
    /// closure of the difference. Only full-dimensional operands (the other cases are
    /// Error::not_supported).
    std::vector<Polytope> set_difference(const Polytope &S) const;

    /// The rows of this polytope, then those of P2: the intersection with
    /// every row kept as it is (intersect drops a P2 that is R^n). One dimension and batch shape.
    Polytope stack_rows(const Polytope &P2) const;

    /// The polytope of the stacked matrices (column by column), of dimension r c.
    Polytope stacked() const;

    /// The convex hull of the union: convex_hull.
    Polytope unite(const Polytope &S) const;

    /// The union with an interval, as a polytope.
    Polytope unite(const Interval &I) const;

    /// The union with a point, as a polytope.
    Polytope unite(const Tensor &p) const;

    /// The vertices (..., p, n), one per row; Error::special_error if only the halfspaces are held.
    const Tensor &V() const;

    /// The vertex matrices (batch..., p, r, c) of a matrix polytope, as they are held.
    Tensor vertex_matrices() const;

    /// The volume: Inf if unbounded, 0 if empty or flat (by the hull of the
    /// vertices). Not a batch.
    double volume() const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    int64_t dim_impl() const override;
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override {
        return rand_point(num_samples, type, rng);
    }
    Tensor rand_point_all_impl() const override { return vertices_impl(); }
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

    // the overrides of the queries and maps of the second batch
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set reduce_impl(int order) const override;
    Set translate_impl(const Tensor &v) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    std::optional<std::vector<std::string>> compact_methods_impl() const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;
    Set enclose_impl(const ContSet &S2) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The parts of a polytope that is built by an operation (in either or both forms).
    struct Parts {
        Tensor A, b, Ae, be, V;
        EmptyMask empty = {};
    };

    explicit Polytope(Parts parts);
};


// Operators ---------------------------------------------------------------------------------------

// Operators: M * P maps, P + S sums, P - v shifts.
Polytope operator-(const Polytope &P, const Tensor &v);

} // namespace cora::sets

// after Polytope is complete: a constrained zonotope holds its factor polytope
#include "cora/sets/con_zonotope/con_zonotope.h"

// ---------------------------------------  END OF CODE  ---------------------------------------- //
