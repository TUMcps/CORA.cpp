// zonotope - the class of zonotopes
//
//           Z = {c + G b | |b|_inf <= 1}
//
// The center c and the generators G, one per row: G b = sum_i b_i G_i. Batch first, as PyTorch: the
// center c is (batch..., elem...), the generators G are (batch..., h, elem...). A vector zonotope
// has elem = (n), a matrix zonotope (Zonotope::matrix) elem = (r, c): a set of matrix-shaped
// points, whose interval enclosure, sum, reduction, containment and volume are the zonotope's; its
// exponential is in mat_exp. Points and directions given to or returned by the operations are (...,
// n), N points (..., N, n), as for every set. Immutable.
//
// Syntax:
//           Zonotope Z(c, G);
//           Zonotope Z(c, G, id);
//           Zonotope A = Zonotope::matrix(M, G);
//           Zonotope Z(I);
//           Zonotope Z(C);
//           Zonotope Z(cZ);
//           Zonotope Z(E);
//           Zonotope Z(P);
//           Zonotope Z(bundle);
//           Zonotope Z(poly);
//           Zonotope Z = Zonotope::origin(n);
//
// Inputs:
//           c - center (batch..., n)
//           G - generators (batch..., h, n), one per row; of a matrix zonotope (batch..., h, r, c)
//           id - one identifier per generator, all different, common to a batch; optional,
//             default: none. Equal identifiers are the same factor (exact_plus)
//           M - center of a matrix zonotope (batch..., r, c)
//           I - an interval of dimension n
//           C - a capsule of dimension n
//           cZ - a constrained zonotope of dimension n; with a method: conversions.cpp
//           E - an ellipsoid of dimension n; with a method: conversions.cpp
//           P - a polytope of dimension n; with a method: conversions.cpp
//           bundle - a zonotope bundle of dimension n
//           poly - a polynomial zonotope of dimension n
//           n - the dimension
//
// Outputs:
//           Z - the zonotope with center c and generators G; the zonotope of I; one that contains
//             the other set; the zonotope {0}
//           A - the matrix zonotope with center M and generators G
//
// Operators:
//           M * Z and matmul(M, Z) (NumPy's M @ x for every point x), Z * M and matmul(Z, M),
//           A * B and matmul(A, B) of a matrix zonotope A, s * Z, Z + Z2 and Z + I (plus),
//           Z + v, Z - v, -Z
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/interval/interval.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/zonotope.m
// CORA: contSet/@zonotope/dim.m
// CORA: contSet/@zonotope/generators.m
// CORA: matrixSet/@matZonotope/matZonotope.m
// CORA: matrixSet/@matZonotope/numgens.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class Polytope;

class Capsule;
class ConPolyZono;
class ConZonotope;
class Ellipsoid;
class ZonoBundle;
class PolyZonotope;
class SpectraShadow;
struct AdaptiveReduction;

/// The private helpers of the zonotope operations that set generator identifiers.
class ZonotopeIds;

/// The set {c + G b | |b|_inf <= 1} of a center and generators, batched, or a set of matrices.
class Zonotope : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor c_;              ///< the center (batch..., elem...)
    Tensor G_;              ///< the generators (batch..., h, elem...), one per row
    int64_t elem_rank_ = 1; ///< the element dims: 1 a vector zonotope, 2 a matrix zonotope
    std::shared_ptr<const std::vector<int64_t>> id_; ///< the identifiers, one per generator

  public:
    /// The class id of Zonotope.
    static constexpr ClassId kClassId = ClassId::zonotope;

    /// The most generators whose corners a containment test enumerates one by one.
    static constexpr int64_t kMaxCornerGenerators = 12;

    /// The matrices E, F, A, C of an observer, for the gain "wang-FRad" of intersect_strip.
    struct StripObserver {
        /// The matrix E of the observer.
        Tensor E;
        /// The matrix F of the observer.
        Tensor F;
        /// The matrix A of the observer.
        Tensor A;
        /// The matrix C of the observer.
        Tensor C;
    };

    /// The lists of tensor_multiplication: perm (P, 3) the ordered triples of generators, comb (C,
    /// 3) the unordered ones (only its row count C is read: the number of generators of the
    /// result), map (P) the column in [0, C) that triple p adds to.
    struct TensorLists {
        /// The ordered triples of generators, one row each.
        std::vector<std::vector<int64_t>> perm;
        /// The unordered triples of generators; only the row count is read.
        std::vector<std::vector<int64_t>> comb;
        /// The column of the unordered list that each ordered triple adds to.
        std::vector<int64_t> map;
    };


    // Construction --------------------------------------------------------------------------------

    /// The zonotope of the center c (batch..., n) and the generators G (batch..., h, n), one
    /// generator per row.
    Zonotope(Tensor c, Tensor G);

    /// The same with an identifier for every generator, all different: equal identifiers in two
    /// sets are the same factor (exact_plus), as in PolyZonotope (PolyZonotope::fresh_ids).
    Zonotope(Tensor c, Tensor G, std::vector<int64_t> id);

    /// The matrix zonotope {C + sum_i b_i G_i | |b|_inf <= 1} of the center C (batch..., r, c) and
    /// the generators G (batch..., h, r, c).
    static Zonotope matrix(Tensor C, Tensor G);

    /// The zonotope of tensors of the shape (elem...), such as images (3, H, W): C (batch...,
    /// elem...), G (batch..., h, elem...). It is the zonotope of the vectors and remembers the
    /// shape (ContSet::tensor_shape); of the rank 2 it is a matrix zonotope.
    static Zonotope tensor(const Tensor &C, const Tensor &G, const Shape &shape);

    /// The same with an identifier for every generator.
    static Zonotope tensor(const Tensor &C, const Tensor &G, const Shape &shape,
                           std::vector<int64_t> id);


    // Basic ---------------------------------------------------------------------------------------

    /// The center c (batch..., elem...) and the generators G (batch..., h, elem...).
    const Tensor &center() const noexcept { return c_; }

    /// The generators G (batch..., h, elem...), one per row.
    const Tensor &generators() const noexcept { return G_; }

    /// The rank of the elements (1 for vectors, 2 for matrices), their shape, the batch shape and
    /// the number h of generators.
    int64_t elem_rank() const noexcept { return elem_rank_; }

    /// The shape of one element: (n) for vectors, (r, c) for matrices.
    Shape elem_shape() const;

    /// The shape of the batch of sets, () for one set.
    Shape batch_shape() const;

    /// The number h of generators.
    int64_t nr_generators() const { return G_.size(static_cast<int>(-1 - elem_rank_)); }

    /// Whether the generators have identifiers.
    bool has_ids() const noexcept { return id_ != nullptr; }

    /// The identifiers of the generators (h), common to a batch; empty without identifiers.
    const std::vector<int64_t> &ids() const noexcept;


    // Conversions ---------------------------------------------------------------------------------

    /// The zonotope of another set class, as the member of that class.
    explicit Zonotope(const Interval &I);

    /// The zonotope of S.zonotope(), which holds the spectrahedral shadow.
    explicit Zonotope(const SpectraShadow &S);

    /// The zonotope that holds a capsule.
    explicit Zonotope(const Capsule &C);

    /// The zonotope of a constrained zonotope, by the method.
    explicit Zonotope(const ConZonotope &cz, const std::string &method = "nullSpace");

    /// The zonotope that holds or lies in an ellipsoid, by the method.
    explicit Zonotope(const Ellipsoid &E, const std::string &method = "outer:box");

    /// The zonotope that holds a polytope, by the method ("outer").
    explicit Zonotope(const Polytope &P, const std::string &method = "outer");

    /// The zonotope of least volume that a zonotope bundle is contained in.
    explicit Zonotope(const ZonoBundle &bundle);

    /// The zonotope that holds a polynomial zonotope.
    explicit Zonotope(const PolyZonotope &poly);

    /// The capsule that holds the zonotope: its interval enclosure in the basis of the left
    /// singular vectors of [-G, G], as a capsule, rotated back. Not a batch.
    Capsule capsule() const;

    /// The zonotope as a constrained polynomial zonotope: its generators are dependent, with the
    /// identity as exponents and the factors 1, ..., h; no independent generators, no constraint.
    ConPolyZono con_poly_zono() const;

    /// The ellipsoid of least volume around the zonotope ("outer:exact") or of greatest volume
    /// inside it ("inner:exact"), or one by the zonotope norm ("outer:norm_bnd", "outer:norm",
    /// "inner:norm"); the same for independent generators. Not a batch.
    Ellipsoid ellipsoid(const std::string &method = "outer:norm_bnd") const;

    /// The zonotope as a polynomial zonotope: its generators are dependent, with the identity as
    /// exponents and the factors 1, ..., h; no independent generators.
    PolyZonotope poly_zonotope() const;

    /// The facets [C; -C] x <= [d; d'] by the cross products of its generators ("exact"), or a set
    /// around it with few: the box and the box in the principal axes intersected ("outer:tight") or
    /// the one of less volume ("outer:volume"). Not a batch.
    Polytope polytope(const std::string &method = "exact") const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;


    // Operations ----------------------------------------------------------------------------------

    /// |c| and |G| entrywise, not the image of the set under abs.
    Zonotope abs() const;

    /// An upper bound (...) of the distance from the center: the smaller of the sum of the
    /// generator lengths and the 2-norm of the radius of the interval enclosure of the zonotope.
    Tensor ball_radius() const;

    /// The point where the ray from `start` (a point of the zonotope; default: the center) in
    /// direction dir (n) leaves the zonotope, a point (n). Not a batch.
    Tensor boundary_point(const Tensor &dir) const;

    /// The point where the ray from the given start point (inside the zonotope) in direction dir
    /// leaves it.
    Tensor boundary_point(const Tensor &dir, const Tensor &start) const;

    /// The box around the zonotope as a zonotope: the same center, one axis generator per
    /// dimension with the radius of that dimension.
    Zonotope box() const;

    /// The Cartesian product with a zonotope, an interval or a point (n2): centers stack,
    /// generators go on the block diagonal.
    Zonotope cart_prod(const Zonotope &Z2) const;

    /// The Cartesian product with an interval, as a zonotope.
    Zonotope cart_prod(const Interval &I) const;

    /// The Cartesian product with a point, as a zonotope.
    Zonotope cart_prod(const Tensor &p) const;

    /// The Cartesian product of a point p (n1) with a zonotope.
    static Zonotope cart_prod(const Tensor &p, const Zonotope &Z);

    /// Without the generators of norm <= tol (method "zeros", the default); "all" also merges the
    /// parallel ones, "aligned" leaves the set as it is. "all" is not for a batch.
    Zonotope compact(const std::optional<std::string> &method = std::nullopt,
                     Tol tol = std::nullopt) const;

    /// Whether C x < d for every x in the zonotope (sufficient: false says nothing); C (k, n)
    /// and d (..., k). For a batch, whether it holds for every member.
    bool constraints_satisfied(const Tensor &C, const Tensor &d) const;

    /// Whether the zonotope contains points (..., n) (a mask), a zonotope or an interval, by the
    /// method; not a batch. Without a tolerance a true of "exact" is a proof; for sets "sampling",
    /// "sampling:primal", "sampling:dual" and "opt" search, where only a false is certain.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the zonotope contains the zonotope S, by the method, up to tol.
    bool contains(const Zonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the zonotope contains the interval I, by the method.
    bool contains(const Interval &I, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the zonotope contains the set S of another class (a polytope, constrained zonotope,
    /// capsule, zonotope bundle, ...), by its facets: "exact", "exact:venum" or "exact:polymax",
    /// as Polytope::contains; no proof.
    bool contains(const ContSet &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the zonotope contains the ellipsoid E, by "exact" (facets, rounded, no proof),
    /// "approx" (its box) or a sampling method, where only a false is certain.
    bool contains(const Ellipsoid &E, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the zonotope contains S, a search ("sampling*", "opt") drawing from rng up to
    /// max_eval samples; only a false is certain.
    bool contains(const Zonotope &S, const std::string &method, Rng &rng,
                  std::optional<int64_t> max_eval = std::nullopt, Tol tol = std::nullopt) const;

    /// The same for an ellipsoid E ("sampling*").
    bool contains(const Ellipsoid &E, const std::string &method, Rng &rng,
                  std::optional<int64_t> max_eval = std::nullopt, Tol tol = std::nullopt) const;

    /// A zonotope that encloses the convex hull of the zonotope and a zonotope, an interval or a
    /// point.
    Zonotope convex_hull(const Zonotope &Z2) const;

    /// The convex hull with an interval, as a zonotope.
    Zonotope convex_hull(const Interval &I) const;

    /// The convex hull with a point, as a zonotope.
    Zonotope convex_hull(const Tensor &p) const;

    /// The corners c + G s for every sign vector s in {-1, 1}^m, as rows (..., 2^m, n): they
    /// contain the vertices, so a convex set holds Z if it holds them. At most 30 generators.
    Tensor corners() const;

    /// An enclosure of {(x' T_i x) x | x in Z}: T[i][k] are the (n, n) matrices of output i,
    /// z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k that enter output i (empty: all).
    Zonotope cubic_map(const std::vector<std::vector<Tensor>> &T,
                       const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// An enclosure of {(x1' T_i x2) x3 | x1 in Z, x2 in Z2, x3 in Z3}, with z_i as above.
    Zonotope cubic_map(const Zonotope &Z2, const Zonotope &Z3,
                       const std::vector<std::vector<Tensor>> &T,
                       const std::vector<std::vector<int64_t>> &ind = {}) const;

    using ContSet::dim;

    /// The rows (rc = 1) or the columns (rc = 2) of the elements; a vector is a column (n, 1).
    int64_t dim(int rc) const;

    /// n generators (as columns, (n, n)) that span a parallelotope of small volume around the
    /// zonotope: of the filter_length1 longest generators, the n-subsets of the filter_length2
    /// largest determinants (default n + 5 and n + 3), and of them the least volume. Not a batch.
    Tensor dominant_directions(std::optional<int> filter_length1 = std::nullopt,
                               std::optional<int> filter_length2 = std::nullopt) const;

    /// A zonotope that encloses both: the generators in common are combined as in
    /// linear_combination, the others of the longer one are kept.
    Zonotope enclose(const Zonotope &Z2) const;

    /// The same with the second zonotope M * Z + Zplus, for a square M (..., n, n): the enclosure
    /// of a set and its image under a map and a shift.
    Zonotope enclose(const Tensor &M, const Zonotope &Zplus) const;

    /// A box in the frame whose first axis is the direction (n), as a zonotope, around the
    /// zonotopes (each reduced to order 1), and the inverse of the frame. Not a batch.
    static std::pair<Zonotope, Tensor> enclose_many(const std::vector<Zonotope> &Zs,
                                                    const Tensor &direction);

    /// A zonotope that contains the points (N, n): method "maiga" (default) or "stursberg"; with a
    /// frame U (n, n) (orthogonal) the interval enclosure of the points in that frame.
    static Zonotope enclose_points(const Tensor &points, const std::string &method = "maiga");

    /// The zonotope that encloses the points (..., N, n), given the directions U.
    static Zonotope enclose_points(const Tensor &points, const Tensor &U);

    /// The Minkowski sum with shared factors, a subset of plus: of two sets with identifiers and no
    /// k, equal identifiers add; else the first min(m, m2, k) generators add by position.
    Zonotope exact_plus(const Zonotope &Z2, std::optional<int64_t> k = std::nullopt) const;

    /// The generators behind the halfspaces of polytope(): entry i holds the indices (0-based) of
    /// the n - 1 generators that span the facets of row i and of row i + k, k = P.b().numel() / 2;
    /// empty for a flat zonotope or a line. Not a batch.
    std::vector<std::vector<int64_t>> facet_generators() const;

    /// The indices (0-based) of the zonotopes of a list without those that another kept one
    /// contains.
    static std::vector<int64_t> filter_out(const std::vector<Zonotope> &Zs);

    /// The matrix zonotope of an interval matrix A (an Interval of matrix bounds): the center
    /// matrix and one generator per entry, column by column.
    static Zonotope from_interval_matrix(const Interval &A);

    /// A random zonotope: dimension (default that of center, else 1..10), center, nr_generators
    /// (default 2 dimension), distribution of the lengths ("uniform", "exp", "gamma").
    static Zonotope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                    const std::optional<Tensor> &center = std::nullopt,
                                    std::optional<int64_t> nr_generators = std::nullopt,
                                    const std::string &distribution = "uniform");

    /// The Euclidean length of every generator, a row (..., 1, m).
    Tensor generator_length() const;

    /// A bound on the Euclidean Hausdorff distance between the zonotope and its box, (...):
    /// method "exact" (sampled directions, the default for n <= 3), "naive" (the norm of the
    /// radius, the default above), "wgreedy" or "wopt". "ell" is not supported.
    Tensor hausdorff_distance_to_box(const std::optional<std::string> &method = std::nullopt) const;

    /// A zonotope that encloses the intersection with a zonotope. Two boxes intersect exactly
    /// (an error if they do not meet, as there is no empty zonotope). Otherwise "averaging"
    /// weights the generators of both; "conZonotope" encloses the exact intersection, not a batch.
    Zonotope intersect(const Zonotope &Z2, const std::string &method = "conZonotope") const;

    /// The intersection with an interval, by the method.
    Zonotope intersect(const Interval &I, const std::string &method = "conZonotope") const;

    /// A zonotope that encloses the intersection with the strips |C x - y| <= phi (C (k, n), phi
    /// and y (k)): center c + L (y - C c), generators [(I - L C) G, L diag(phi)] for a gain L.
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const std::string &method = "normGen") const;

    /// The intersection with the strip around y, for the observer matrices.
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const Tensor &lambda) const;

    /// The same with the matrices of a StripObserver.
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const StripObserver &aux) const;

    /// Always true: a zonotope is bounded.
    bool is_bounded() const;

    /// Whether the set has an interior: the generators have rank n, singular values up to tol
    /// times the largest counting as zero. While answers are checked (linprog_checked) a true is
    /// in addition proved. Not a batch.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the zonotope lies in a lower-dimensional subspace, and a basis of the span if so.
    std::pair<bool, Tensor> is_full_dim_subspace(Tol tol = std::nullopt) const;

    /// Whether the zonotope and a zonotope, an interval or points (..., n) (one flag per point)
    /// intersect, S enlarged by tol (default: 0; points: as contains). "exact": a linear program,
    /// false only with a proof; "approx": the boxes. Not a batch.
    bool is_intersecting(const Zonotope &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the zonotope intersects the interval I, by the method.
    bool is_intersecting(const Interval &I, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the zonotope intersects each point p, by the method.
    Mask is_intersecting(const Tensor &p, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the zonotope equals a zonotope, an interval or a point (n): the centers agree (as
    /// within_tol) and so do the generators after compact "all", up to order and sign. Not a batch.
    /// tol default: the repository tolerance.
    bool isequal(const Zonotope &S, Tol tol = std::nullopt) const;

    /// Whether the zonotope equals the interval I.
    bool isequal(const Interval &I, Tol tol = std::nullopt) const;

    /// Whether the zonotope equals the point p.
    bool isequal(const Tensor &p, Tol tol = std::nullopt) const;

    /// The zonotope in N dimensions whose state dims[i] is state i (a permutation: new dimensions
    /// would be unbounded).
    Zonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// Encloses the segments between matching points of Z and Z2 = M*Z + t (same generator
    /// factors): 2m + 1 generators.
    Zonotope linear_combination(const Zonotope &Z2) const;

    /// M * Z for a matrix M (..., k, n): exact, {M x | x in Z} (NumPy's M @ x for every point; for
    /// a matrix zonotope M (k, r) times every matrix (r, c)). The batch dims of M broadcast.
    Zonotope linear_map(const Tensor &M) const;

    /// Z @ M, {x @ M | x in Z}: for a vector zonotope M' x, for a matrix zonotope X M.
    Zonotope matmul_right(const Tensor &M) const;

    /// [M] * Z for an interval matrix (an Interval with (..., n, n) bounds): an enclosure.
    Zonotope linear_map(const Interval &M) const;

    /// The matrix polytope of the corner matrices of a matrix zonotope: the same set. Not a batch.
    Polytope mat_polytope() const;

    /// The same set as a matrix zonotope of n x 1 matrices.
    Zonotope mat_zonotope() const;

    /// A B of two matrix zonotopes, an enclosure: C_A C_B, then G_A(i) C_B, C_A G_B(j) and G_A(i)
    /// G_B(j), j fastest. For a vector zonotope B, {A x | x in B}: C c, C g_j, G_i c and G_i g_j,
    /// the generators of A fastest. A 1 x 1 scalar factor is refused.
    Zonotope matmul(const Zonotope &B) const;

    /// The Minkowski difference with a zonotope, an interval or a point, by scaling the generators:
    /// "inner" (default), "exact" (2-D or aligned), "outer", "outer:coarse", "inner:conZonotope",
    /// "inner:RaghuramanKoeln" or "outer:scaling"; an empty result is an error. Not a batch.
    using ContSet::mink_diff;

    /// The Minkowski difference with a zonotope, by the method.
    Zonotope mink_diff(const Zonotope &subtrahend, const std::string &method = "inner") const;

    /// The Minkowski difference with an interval, by the method.
    Zonotope mink_diff(const Interval &subtrahend, const std::string &method = "inner") const;

    /// The Minkowski difference with a point, by the method.
    Zonotope mink_diff(const Tensor &p, const std::string &method = "inner") const;

    /// The distance from the center to the boundary () (the largest ball about the center in
    /// the set; 0 if the set is flat) and the nearest point of the boundary (n). Not a batch.
    std::pair<Tensor, Tensor> minnorm() const;

    /// The point of the zonotope of largest norm (the 2-norm only, at most 24 generators): the
    /// vertex that gives norm(Euclidean, "exact"). Not a batch.
    Tensor norm_maximizer(Tensor::Norm type = Tensor::Norm::two) const;

    /// The origin {0} in n dimensions (no generators), n >= 1.
    static Zonotope origin(int64_t n);

    /// n - m orthonormal vectors, one per row, orthogonal to the m generators (none if m >= n).
    /// Not a batch.
    Tensor orth_vectors() const;

    /// The Minkowski sum: the centers add, the generators are joined.
    Zonotope plus(const Zonotope &Z2) const;

    /// The Minkowski sum with an interval: its center adds, its radius becomes n axis generators.
    Zonotope plus(const Interval &I) const;

    /// The zonotope shifted by the point v (..., elem...), one number for every entry: Z + v (and Z
    /// - v).
    Zonotope plus(const Tensor &v) const;

    /// The zonotope in N dimensions whose state dims[i] is state i of this one and zero elsewhere;
    /// dims lists positions 0..N-1, a repeated one keeps the last.
    Zonotope project_high_dim(int64_t N, const std::vector<int64_t> &dims) const;

    /// An enclosure of {(x' Q_i x)_i | x in Z}: Q[i] are the (n, n) matrices of the outputs. Its
    /// center and generators are the squares, then the mixed terms; with at
    /// most one nonzero Q a single box generator. (matZonotope entries of Q are not supported.)
    Zonotope quad_map(const std::vector<Tensor> &Q) const;

    /// An enclosure of {(x1' Q_i x2)_i | x1 in Z, x2 in Z2}.
    Zonotope quad_map(const Zonotope &Z2, const std::vector<Tensor> &Q) const;

    using ContSet::rand_point;

    /// num_samples random points (..., num_samples, n) of a type (rand_point.cpp): "standard",
    /// "extreme" (corners of the factors, which may give inner points); not of a batch "boundary",
    /// "radius", "gaussian" and the uniform walks.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;

    /// The rank of the generators (singular values up to tol count as zero). Not a batch. tol
    /// default: the repository tolerance (docs/architecture.md).
    int64_t rank(Tol tol = std::nullopt) const;

    /// A zonotope of at most order * n generators (n the dimension) that contains this one, by
    /// Girard's method: the longest generators stay, the others become a box. Not a batch.
    Zonotope reduce(int order = 1) const;

    /// The reduction by the method of that name (see choices("Zonotope.reduce", "method")) to
    /// `order` generators per dimension; for "adaptive" the order is the share diag_percent. Not a
    /// batch.
    Zonotope reduce(const std::string &method, double order = 1,
                    std::optional<int> filter_length1 = std::nullopt,
                    std::optional<int> filter_length2 = std::nullopt, int option = 1) const;

    /// The reduction by the adaptive method: the generators of least Girard metric are boxed
    /// while the box's distance stays within diag_percent of ||box(Z)||; the others stay in
    /// order, then n box generators. Not a batch.
    Zonotope reduce_adaptive(double diag_percent) const;

    /// What reduce_adaptive did: the zonotope, the bound of the Hausdorff distance to this one, and
    /// which generators became the box.
    AdaptiveReduction reduce_adaptive_report(double diag_percent) const;

    /// The picked generators clustered by direction (option 1: k-means), boxed in the cluster
    /// directions. Not a batch.
    Zonotope reduce_cluster(int order = 1, int option = 1) const;

    /// The reduction by Combastel's method: the shortest generators become a box.
    Zonotope reduce_combastel(int order = 1) const;

    /// The reduced generators become a parallelotope of small volume around them, optimized by one
    /// linear program per row of its inverse. Not a batch.
    Zonotope reduce_const_opt(int order = 1) const;

    /// The generators with the 0-based indices idx are replaced by their box. Not a batch.
    Zonotope reduce_idx(const std::vector<int64_t> &idx) const;

    /// The reduction by Method A: the picked generators in the box of the n of them whose
    /// parallelotope has the least volume. Not a batch.
    Zonotope reduce_meth_a(int order = 1) const;

    /// The reduction by Method B: as Method A among the filter_length (default n + 8) longest
    /// picked generators. Not a batch.
    Zonotope reduce_meth_b(int order = 1, std::optional<int> filter_length = std::nullopt) const;

    /// The reduction by Method C: as Method A on the generators normalized by their box, among the
    /// filter_length1 (default n + 8) longest and the filter_length2 (default n + 3) subsets of
    /// largest |det|. Not a batch.
    Zonotope reduce_meth_c(int order = 1, std::optional<int> filter_length1 = std::nullopt,
                           std::optional<int> filter_length2 = std::nullopt) const;

    /// The `intersections` parallelotopes of least volume among those of n generators, each of
    /// which contains the zonotope. Not a batch.
    std::vector<Zonotope> reduce_meth_e(int intersections = 1) const;

    /// The parallelotope that results from merging the shortest generator into the most
    /// correlated one until n are left. Not a batch.
    Zonotope reduce_meth_f() const;

    /// Removes one generator at a time and rescales n others (method minVolume, VSF, TSF,
    /// shortestGenVol, shortestGenTSF, scalingDet) down to `order`; the volume of the result for
    /// minVolume, shortestGenVol or compose_volume. Not a batch.
    std::pair<Zonotope, std::optional<double>>
    reduce_min_sub(const std::string &method, std::optional<double> order = std::nullopt,
                   bool compose_volume = false) const;

    /// The reduction by the principal axes: with more than n * order nonzero generators, all but
    /// the n (order - 1) costliest to box become their box in their principal axes. Not a batch.
    Zonotope reduce_pca(int order = 1) const;

    /// The kept generators grown by the removed ones, which are distributed over frames of n kept
    /// generators. Not a batch.
    Zonotope reduce_redistribute(int order = 1) const;

    /// The reduction by principal axes improved by linear programs after Sadraddini and Tedrake.
    /// Not a batch.
    Zonotope reduce_sadraddini(int order = 1) const;

    /// Girard's template scaled by the factors of least total length that still enclose the
    /// zonotope (a linear program), enlarged by about 1e-12 if linprog_checked. Not a batch.
    Zonotope reduce_scale(int order = 1) const;

    /// Girard's template scaled by the factors of least Hausdorff distance that still enclose the
    /// zonotope, and an upper bound on that distance. Not a batch.
    std::pair<Zonotope, double> reduce_scale_hausdorff(int order = 1) const;

    /// The reduction by the method of Scott et al.: the cheapest generators in volume are merged
    /// into n independent ones. Not a batch.
    Zonotope reduce_scott(int order = 1) const;

    /// A zonotope inside this one with at most order * n generators, method "yang", "raghuraman",
    /// "kochdumper", "scale", "boxLP", "boxCone", "boxWetzlinger", "cluster" or "sadraddini".
    Zonotope reduce_under_approx(const std::string &method, double order) const;

    /// The reduction by the method of Valero et al.: the shortest generators are absorbed in n
    /// well-conditioned ones. Not a batch.
    Zonotope reduce_valero(int order = 1) const;

    /// Whether the zonotope is also a set of the class ("origin", "point", "interval",
    /// "capsule", ...), judged after dropping the zero generators; tol default 0. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// A matrix zonotope of the shape (rows, cols) with the same entries, read and written column
    /// by column as MATLAB's reshape.
    Zonotope reshape(int64_t rows, int64_t cols) const;

    /// The rotation by angle (radians) in the plane of the two states dims (0-based, different):
    /// the center and every generator turn by [cos -sin; sin cos] there. Exact in real numbers.
    Zonotope rotate(const std::vector<int64_t> &dims, double angle) const;

    /// A simplex (n + 1 halfspaces) that contains the zonotope. Not a batch.
    Polytope simplex() const;

    /// The two halves of the box around the zonotope cut at the center of coordinate N (0-based),
    /// and the list for every coordinate (split(Z)). The pieces enclose Z. The generators of the
    /// box are indexed by coordinate, so a flat coordinate does not shift the index.
    std::pair<Zonotope, Zonotope> split(int64_t N) const;

    /// The two zonotopes that halve it along the generator of largest length.
    std::vector<std::pair<Zonotope, Zonotope>> split() const;

    /// The two halves along generator N (0-based) of the zonotope reduced to at most max_order:
    /// centers c -+ g_N/2, that generator halved. They cover Z.
    std::pair<Zonotope, Zonotope> split(int64_t N, int max_order) const;

    /// The pieces cut off by a plane through the zonotope normal to dir: the generators lose their
    /// share along dir, which becomes the one generator of the halves. Not a batch.
    std::pair<Zonotope, Zonotope> split(const Tensor &dir) const;

    /// As above for the direction aux_dir with the part along orig_dir removed.
    std::pair<Zonotope, Zonotope> split(const Tensor &orig_dir, const Tensor &aux_dir) const;

    /// The two halves by the plane through the zonotope normal to dir as bundles of the zonotope
    /// and a half of a box around it along dir: tighter than split(dir). Not a batch.
    std::pair<ZonoBundle, ZonoBundle> split_bundle(const Tensor &dir) const;

    /// The pieces on the two sides of the plane a'x = d: both halves of the direction split at that
    /// plane, or the zonotope alone if the plane misses it. Not a batch.
    std::vector<Zonotope> split(const Tensor &a, double d) const;

    /// The two halves along the generator g_j of largest sum_k |g_j' g_k|. No generator: the
    /// zonotope twice. Not a batch.
    std::pair<Zonotope, Zonotope> split_first_gen() const;

    /// The two halves along the longest generator, centers c + g/2 first; no generator: the
    /// zonotope twice. Not a batch.
    std::pair<Zonotope, Zonotope> split_longest_gen() const;

    /// A batch of zonotopes of one dimension (and batch shape) as one; those with fewer generators
    /// than the most are padded with zero generators.
    static Zonotope stack(const std::vector<Zonotope> &Zs);

    /// The vector zonotope of a matrix zonotope's matrices stacked column by column: rows * cols
    /// dimensions.
    Zonotope stacked() const;

    /// A zonotope (0, H) that encloses {sum_jkl M[i, j, k, l] x_j x_k x_l | x in Z} for a
    /// zonotope centered at the origin and a tensor M (n, n, n, n).
    Zonotope tensor_multiplication(const Tensor &M, const TensorLists &list) const;

    /// The same for a tensor in a zonotope {M_c + sum_i b_i M_i | |b|_inf <= 1} (M_c and the M_i
    /// third-order tensors): the Minkowski sum of the results for M_c and for every M_i.
    Zonotope tensor_multiplication_zono(const Tensor &M_center,
                                        const std::vector<Tensor> &M_generators,
                                        const TensorLists &list) const;

    /// The transpose of every matrix of a matrix zonotope: exact.
    Zonotope transpose() const;

    /// The vertices c +- sum_j sign(s_i' g_j) g_j for the directions s_i, the rows of S_rows
    /// (k, n), as rows (..., 2k, n); a subset of the zonotope. Not a batch without S_rows.
    Tensor underapproximate() const;

    /// A zonotope inside this one, as the rows of S select generators.
    Tensor underapproximate(const Tensor &S_rows) const;

    /// A zonotope that contains the union with the sets Zs: method "linprog" (default), "iterative"
    /// or "parallelotope". order: the pairwise enclosure of the first two reduced to it. Not a
    /// batch.
    Zonotope unite(const std::vector<Zonotope> &Zs, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;

    /// The union with a zonotope, enclosed by a zonotope, by the method.
    Zonotope unite(const Zonotope &Z2, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;

    /// The union with an interval, enclosed by a zonotope, by the method.
    Zonotope unite(const Interval &I, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;

    /// The union with a point, enclosed by a zonotope, by the method.
    Zonotope unite(const Tensor &p, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;

    /// The 2^h corner matrices C +- G_1 +- ... +- G_h of a matrix zonotope, one tensor (K, rows,
    /// cols) per batch member, each once, in ascending lexicographic order. At most 20 generators.
    std::vector<Tensor> vertex_matrices() const;

    /// The volume (...): method "exact" (default) is 2^n times the sum of |det| over the
    /// n-subsets of generators, "alamo" is a lower bound, "reduce" the exact volume after the
    /// reduction "pca" to the order.
    Tensor volume(const std::string &method = "exact", int order = 5) const;

    /// The mean over the projections onto dims consecutive coordinates (default n) of the dims-th
    /// root of the volume of the polytope P over the volume of the zonotope. Not a batch.
    double volume_ratio(const Polytope &P, std::optional<int64_t> dims = std::nullopt) const;

    /// The norm () of the point p (n) w.r.t. the zonotope centered at the origin (its
    /// center is ignored): min s with G beta = p, |beta|_inf <= s, by a linear program; infinity if
    /// p is not in the span of the generators. Not a batch.
    Tensor zonotope_norm(const Tensor &p) const;

    /// The norm and the minimizer beta (m) (an empty (0) if the norm is infinite); a
    /// warning if the center is not the origin, as the minimizer is then not valid.
    std::pair<Tensor, Tensor> zonotope_norm_minimizer(const Tensor &p) const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    int64_t dim_impl() const override;
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    // the point as well
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override {
        return rand_point(num_samples, type, rng);
    }
    Tensor rand_point_all_impl() const override { return vertices_impl(); }
    Tensor rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Tensor volume_impl(const std::string &method, int order) const override {
        return volume(method, order);
    }
    Tensor boundary_point_impl(const Tensor &dir, const Tensor &start) const override {
        return boundary_point(dir, start);
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;

    // The generic operations of ContSet, which a zonotope answers by its own (defined beside them).
    Set translate_impl(const Tensor &v) const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;
    std::optional<std::vector<std::string>> compact_methods_impl() const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set times_impl(const Tensor &factor) const override;
    Set enlarge_impl(const Tensor &factor) const override;
    Set uminus_impl() const override;
    Set vectors_impl() const override;
    bool matrix_storage_impl(const Shape &shape) override;
    Set reduce_impl(int order) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Tensor norm_impl(Tensor::Norm type, const std::string &method) const override;
    Set enclose_impl(const ContSet &S2) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    // the zonotope of the given element rank, and the operators that keep it
    /// plus of two sets of which one holds tensors (ContSet::tensor_shape).
    Zonotope sum_of_tensors(const Zonotope &Z2) const;
    Zonotope sum_of_tensors(const Interval &I) const;

    /// plus of a point to a set of tensors.
    Zonotope shifted_tensors(const Tensor &p) const;

    // the rank comes first: Zonotope(c, G, {1}) is the one with identifiers; id: checked ones
    Zonotope(int64_t elem_rank, Tensor c, Tensor G,
             std::shared_ptr<const std::vector<int64_t>> id = nullptr);
    friend class ZonotopeIds;
    friend Zonotope operator*(double s, const Zonotope &Z);
    friend Zonotope operator-(const Zonotope &Z);
};

/// What Zonotope::reduce_adaptive did (reduce_adaptive_report).
struct AdaptiveReduction {
    /// The reduced zonotope.
    Zonotope zonotope;
    /// A bound of the Hausdorff distance between the zonotope and the reduced one.
    double error = 0;
    /// The indices (0-based, ascending) of the generators that became the box.
    std::vector<int64_t> reduced;
};


// Operators ---------------------------------------------------------------------------------------

// M * Z and matmul(M, Z) map (M @ Z), matmul(Z, M) is Z @ M; see the file docstring.
inline Zonotope matmul(const Tensor &M, const Zonotope &Z) { return Z.linear_map(M); }

/// The matrix product Z @ M, as matmul_right.
inline Zonotope matmul(const Zonotope &Z, const Tensor &M) { return Z.matmul_right(M); }

/// The product A * B of two matrix zonotopes.
Zonotope operator*(const Zonotope &A, const Zonotope &B);

/// The matrix product A @ B of two matrix zonotopes.
inline Zonotope matmul(const Zonotope &A, const Zonotope &B) { return A.matmul(B); }

/// The product A * M of a matrix zonotope and a matrix.
Zonotope operator*(const Zonotope &A, const Tensor &M);

/// The zonotope Z scaled by the number s.
Zonotope operator*(double s, const Zonotope &Z);

/// The zonotope Z scaled by the number s, from the right.
Zonotope operator*(const Zonotope &Z, double s);

/// The sum of an interval and a zonotope, as a zonotope.
Zonotope operator+(const Interval &I, const Zonotope &Z);
/// -Z: centre and generators negated, like ContSet::uminus.
Zonotope operator-(const Zonotope &Z);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
