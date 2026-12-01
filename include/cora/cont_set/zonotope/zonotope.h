// zonotope - the class of zonotopes Z = {c + G b | |b|_inf <= 1}, as CORA's zonotope
//
// Batch first, as PyTorch: the center c is (batch..., elem...), the generators G are
// (batch..., h, elem...), one generator per row (#163). A vector zonotope has elem = (n), a matrix
// zonotope (Zonotope::matrix, CORA's matZonotope) elem = (r, c): a set of matrix-shaped points,
// whose box, sum, reduction, containment and volume are the zonotope's; its exponential is in
// mat_exp. Points and directions given to or returned by the operations are (..., n), N points
// (..., N, n), as for every set. Immutable. Not the competition's zonotope.
//
// Syntax:
//           Zonotope Z(c, G);   Zonotope A = Zonotope::matrix(C, G);
//           Zonotope Z = Zonotope::generate_random(rng);
//
// Operators:
//           M * Z and matmul(M, Z) (NumPy's M @ x for every point x), Z * M and matmul(Z, M),
//           A * B and matmul(A, B) of a matrix zonotope A, s * Z, Z + Z2 and Z + I (plus),
//           Z + v, Z - v, -Z
//
// Operations:
//           one file each in src/cont_set/zonotope/, named as CORA's @zonotope; the constructor
//           checks its input (zonotope.cpp)
//
// See also: cora/cont_set/cont_set.h, cora/cont_set/interval/interval.h

// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/zonotope.m
// CORA: contSet/@zonotope/dim.m
// CORA: contSet/@zonotope/generators.m
// CORA: matrixSet/@matZonotope/matZonotope.m
// CORA: matrixSet/@matZonotope/numgens.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"

#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {

class Polytope;

class Capsule;
class ConZonotope;
class Ellipsoid;
class ZonoBundle;
class PolyZonotope;
class Zonotope : public ContSet {
  public:
    static constexpr ClassId kClassId = ClassId::zonotope;

    /// The zonotope of another set class, as the member of that class (CORA's zonotope(S)).
    explicit Zonotope(const Interval &I);
    explicit Zonotope(const Capsule &C);
    explicit Zonotope(const ConZonotope &cz, const std::string &method = "nullSpace");
    explicit Zonotope(const Ellipsoid &E, const std::string &method = "outer:box");
    explicit Zonotope(const Polytope &P, const std::string &method = "outer");
    explicit Zonotope(const ZonoBundle &bundle);
    explicit Zonotope(const PolyZonotope &poly);
    /// The most generators whose corners a containment test enumerates one by one.
    static constexpr int64_t kMaxCornerGenerators = 12;

    /// The zonotope of the center c (batch..., n) and the generators G (batch..., h, n), one
    /// generator per row.

    Zonotope(Tensor c, Tensor G);

    /// The matrix zonotope {C + sum_i b_i G_i | |b|_inf <= 1} of the center C (batch..., r, c) and
    /// the generators G (batch..., h, r, c).
    static Zonotope matrix(Tensor C, Tensor G);

    /// The matrix zonotope of an interval matrix A (an Interval of matrix bounds): the center
    /// matrix and one generator per entry, column by column (CORA's intervalMatrix.matZonotope).
    static Zonotope from_interval_matrix(const Interval &A);

    /// A random zonotope, as CORA's generateRandom: dimension (default that of center, else
    /// 1..10), center, nr_generators (default 2 dimension), distribution of the lengths
    /// ("uniform", "exp", "gamma").
    static Zonotope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                    const std::optional<Tensor> &center = std::nullopt,
                                    std::optional<int64_t> nr_generators = std::nullopt,
                                    const std::string &distribution = "uniform");

    // Construction --------------------------------------------------------------------------------

    /// The center c (batch..., elem...) and the generators G (batch..., h, elem...).
    const Tensor &center() const noexcept { return c_; }
    const Tensor &generators() const noexcept { return G_; }

    /// The rank of the elements (1 for vectors, 2 for matrices), their shape, the batch shape and
    /// the number h of generators.
    int64_t elem_rank() const noexcept { return elem_rank_; }
    Shape elem_shape() const;
    Shape batch_shape() const;
    int64_t nr_generators() const { return G_.size(static_cast<int>(-1 - elem_rank_)); }

    using ContSet::rand_point;

    /// N random points c + G b, rows (..., N, n): b ~ U[-1, 1]^m for type "standard", b from
    /// the corners {-1, 1}^m (points on the boundary) for "extreme".
    Tensor rand_point(int64_t N, Rng &rng, const std::string &type) const;

    // Linear and set operations -------------------------------------------------------------------

    /// M * Z for a matrix M (..., k, n): exact, {M x | x in Z} (NumPy's M @ x for every point; for
    /// a matrix zonotope M (k, r) times every matrix (r, c)). The batch dims of M broadcast.
    Zonotope linear_map(const Tensor &M) const;

    /// Z @ M, {x @ M | x in Z}: for a vector zonotope M' x, for a matrix zonotope X M.
    Zonotope matmul_right(const Tensor &M) const;

    /// [M] * Z for an interval matrix (an Interval with (..., n, n) bounds): an enclosure.
    Zonotope linear_map(const Interval &M) const;

    /// The Minkowski sum: the centers add, the generators are joined.
    Zonotope plus(const Zonotope &Z2) const;

    /// The Minkowski sum with a box: its center adds, its radius becomes n axis generators.
    Zonotope plus(const Interval &I) const;

    /// A batch of zonotopes of one dimension (and batch shape) as one; those with fewer generators
    /// than the most are padded with zero generators.
    static Zonotope stack(const std::vector<Zonotope> &Zs);

    /// A zonotope of at most order * n generators (n the dimension) that contains this one, by
    /// Girard's method: the longest generators stay, the others become a box. Not a batch.
    Zonotope reduce(int order = 1) const;

    /// CORA's reduce(Z, 'adaptive', diag_percent): the generators of least Girard metric are boxed
    /// while the box's distance stays within diag_percent of ||box(Z)|| (CORALean's
    /// reduceAdaptive); the others stay in order, then n box generators. Not a batch.
    Zonotope reduce_adaptive(double diag_percent) const;

    /// CORA's reduce(Z, 'pca', 1): with more nonzero generators than dimensions, the box of the
    /// generators in their principal axes (the left singular vectors of G G'). Not a batch.
    Zonotope reduce_pca() const;

    /// Encloses the segments between matching points of Z and Z2 = M*Z + t (same generator
    /// factors): 2m + 1 generators.
    Zonotope linear_combination(const Zonotope &Z2) const;

    /// |c| and |G| entrywise, as CORA computes it: not the image of the set under abs.
    Zonotope abs() const;

    /// The box around the zonotope as a zonotope: the same center, one axis generator per
    /// dimension with the radius of that dimension.
    Zonotope box() const;

    /// Without the generators of norm <= tol (method "zeros", the default); "all" also merges the
    /// parallel ones, "aligned" leaves the set as it is (as CORA). "all" is not for a batch.
    Zonotope compact(const std::optional<std::string> &method = std::nullopt,
                     Tol tol = std::nullopt) const;

    // Combining with other sets -------------------------------------------------------------------

    /// The Cartesian product with a zonotope, a box or a point (n2): centers stack,
    /// generators go on the block diagonal.
    Zonotope cart_prod(const Zonotope &Z2) const;
    Zonotope cart_prod(const Interval &I) const;
    Zonotope cart_prod(const Tensor &p) const;

    /// The Cartesian product of a point p (n1) with a zonotope.
    static Zonotope cart_prod(const Tensor &p, const Zonotope &Z);

    /// A zonotope that encloses both (CORA's enclose): the generators in common are combined
    /// as in linear_combination, the others of the longer one are kept.
    Zonotope enclose(const Zonotope &Z2) const;

    /// The same with the second zonotope M * Z + Zplus (CORA's enclose(Z, M, Zplus)), for a
    /// square M (..., n, n): the enclosure of a set and its image under a map and a shift.
    Zonotope enclose(const Tensor &M, const Zonotope &Zplus) const;

    /// A zonotope that encloses the convex hull of the zonotope and a zonotope, a box or a point.
    Zonotope convex_hull(const Zonotope &Z2) const;
    Zonotope convex_hull(const Interval &I) const;
    Zonotope convex_hull(const Tensor &p) const;

    /// A zonotope that encloses the intersection with a zonotope. Two boxes intersect exactly (an
    /// error if they do not meet, as the empty set is not a class yet). Otherwise "averaging"
    /// weights the generators of both; "conZonotope" (CORA's default) needs ConZonotope.
    Zonotope intersect(const Zonotope &Z2, const std::string &method = "conZonotope") const;
    Zonotope intersect(const Interval &I, const std::string &method = "conZonotope") const;

    /// Whether C x < d for every x in the zonotope (sufficient: false says nothing); C (k, n)
    /// and d (..., k). For a batch, whether it holds for every member.
    bool constraints_satisfied(const Tensor &C, const Tensor &d) const;

    /// An enclosure of {(x' T_i x) x | x in Z}: T[i][k] are the (n, n) matrices of output i,
    /// z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k that enter output i (empty: all).
    Zonotope cubic_map(const std::vector<std::vector<Tensor>> &T,
                       const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// An enclosure of {(x1' T_i x2) x3 | x1 in Z, x2 in Z2, x3 in Z3}, with z_i as above.
    Zonotope cubic_map(const Zonotope &Z2, const Zonotope &Z3,
                       const std::vector<std::vector<Tensor>> &T,
                       const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// A bound on the Euclidean Hausdorff distance between the zonotope and its box, (...):
    /// method "exact" (sampled directions, CORA's default for n <= 3), "naive" (the norm of the
    /// radius, the default above), "wgreedy" or "wopt". "ell" is not supported.
    Tensor hausdorff_distance_to_box(const std::optional<std::string> &method = std::nullopt) const;

    /// n generators (as columns, (n, n)) that span a parallelotope of small volume around the
    /// zonotope: of the filter_length1 longest generators, the n-subsets of the filter_length2
    /// largest determinants, and of them the least volume (CORA: n + 5 and n + 3). Not a batch.
    Tensor dominant_directions(std::optional<int> filter_length1 = std::nullopt,
                               std::optional<int> filter_length2 = std::nullopt) const;

    /// Whether the zonotope contains the points p (..., n), a zonotope or a box, up to tol; method
    /// "exact", "exact:venum", "approx" or "approx:st". The points answer a mask, one flag per
    /// point (..., a 0-d mask for one point). Not a batch.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;
    bool contains(const Zonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;
    bool contains(const Interval &I, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// The point where the ray from `start` (a point of the zonotope; default: the center) in
    /// direction dir (n) leaves the zonotope, a point (n). Not a batch.
    Tensor boundary_point(const Tensor &dir) const;
    Tensor boundary_point(const Tensor &dir, const Tensor &start) const;

    // Measures, predicates and further constructions ---------------------------------------------

    /// The Minkowski sum in which the first min(m, m2, k) generators are added pairwise (the
    /// sums of points with the same coefficients on them), a subset of the plus; k defaults to all.
    Zonotope exact_plus(const Zonotope &Z2, std::optional<int64_t> k = std::nullopt) const;

    /// The indices (0-based) of the zonotopes of a list that no other one contains (CORA's
    /// filterOut keeps the cells that no union of the others covers; this is the easy cover).
    static std::vector<int64_t> filter_out(const std::vector<Zonotope> &Zs);

    /// A simplex (n + 1 halfspaces) that contains the zonotope (CORA's simplex). Not a batch.
    Polytope simplex() const;

    /// The same set in halfspace form (CORA's polytope): the facets [C; -C] x <= [d; d'] of the
    /// cross products of its generators, in CORALean's order and arithmetic. Not a batch.
    Polytope polytope() const;

    /// The same set as a matrix zonotope of n x 1 matrices (CORA's zonotope.matZonotope).
    Zonotope mat_zonotope() const;

    // Matrix zonotopes ----------------------------------------------------------------------------

    /// The vector zonotope of a matrix zonotope's matrices stacked column by column (CORA's
    /// matZonotope.zonotope, MATLAB's vec): rows * cols dimensions.
    Zonotope stacked() const;

    /// A B of two matrix zonotopes, an enclosure: C_A C_B, then G_A(i) C_B, C_A G_B(j) and
    /// G_A(i) G_B(j), j fastest (CORALean's order). For a vector zonotope B, {A x | x in B}: C c,
    /// C g_j, G_i c and G_i g_j, the generators of A fastest. A 1 x 1 scalar factor is refused.
    Zonotope matmul(const Zonotope &B) const;

    /// The transpose of every matrix of a matrix zonotope: exact.
    Zonotope transpose() const;

    /// The 2^h corner matrices C +- G_1 +- ... +- G_h of a matrix zonotope, one tensor (K, rows,
    /// cols) per batch member, each once, in ascending lexicographic order. At most 20 generators.
    std::vector<Tensor> vertex_matrices() const;

    /// The Euclidean length of every generator, a row (..., 1, m).
    Tensor generator_length() const;

    /// Always true: a zonotope is bounded.
    bool is_bounded() const;

    /// Whether the generators span the space (their rank is n; singular values up to tol count as
    /// zero), and with the second form also a basis (n, r) of their span (the identity if full).
    /// Not a batch. tol default: the repository tolerance (docs/architecture.md).
    bool is_full_dim(Tol tol = std::nullopt) const;
    std::pair<bool, Tensor> is_full_dim_subspace(Tol tol = std::nullopt) const;

    /// Whether the zonotope equals a zonotope, a box or a point (n): the centers agree (as
    /// within_tol) and so do the generators after compact "all", up to order and sign. Not a batch.
    /// tol default: the repository tolerance.
    bool isequal(const Zonotope &S, Tol tol = std::nullopt) const;
    bool isequal(const Interval &I, Tol tol = std::nullopt) const;
    bool isequal(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether the zonotope and a zonotope, a box or points (..., n) (a mask, one flag per point)
    /// intersect, with S enlarged by tol (default: the repository tolerance). method "exact"
    /// decides by a linear program, "approx" tests the boxes around the sets. Not a batch.
    bool is_intersecting(const Zonotope &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;
    bool is_intersecting(const Interval &I, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;
    Mask is_intersecting(const Tensor &p, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// The zonotope in N dimensions whose state dims[i] is state i (a permutation: new dimensions
    /// would be unbounded). CORA's lift_ projects onto dims, the inverse permutation.
    Zonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The distance from the center to the boundary () (the largest ball about the center in
    /// the set; 0 if the set is flat) and the nearest point of the boundary (n). Not a batch.
    std::pair<Tensor, Tensor> minnorm() const;

    /// The matrices E, F, A, C of an observer, for the gain "wang-FRad" of intersect_strip.
    struct StripObserver {
        Tensor E, F, A, C;
    };

    /// A zonotope that encloses the intersection with the strips |C x - y| <= phi (C (k, n), phi
    /// and y (k)): center c + L (y - C c), generators [(I - L C) G, L diag(phi)] for a gain L.
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const std::string &method = "normGen") const;
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const Tensor &lambda) const;
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const StripObserver &aux) const;

    /// A zonotope that contains the points (N, n): method "maiga" (default) or "stursberg"; with a
    /// frame U (n, n) (orthogonal) the box around the points in that frame.
    static Zonotope enclose_points(const Tensor &points, const std::string &method = "maiga");
    static Zonotope enclose_points(const Tensor &points, const Tensor &U);

    /// A box in the frame whose first axis is the direction (n), as a zonotope, around the
    /// zonotopes (each reduced to order 1), and the inverse of the frame. Not a batch.
    static std::pair<Zonotope, Tensor> enclose_many(const std::vector<Zonotope> &Zs,
                                                    const Tensor &direction);

    /// The Minkowski difference with a zonotope, a box or a point, by scaling the generators:
    /// method "approx" (default), "inner", "exact" (two dimensions, or aligned generators),
    /// "outer", "outer:coarse"; an empty result is an error (no empty set yet). Not a batch.
    using ContSet::mink_diff;
    Zonotope mink_diff(const Zonotope &subtrahend, const std::string &method = "approx") const;
    Zonotope mink_diff(const Interval &subtrahend, const std::string &method = "approx") const;
    Zonotope mink_diff(const Tensor &p, const std::string &method = "approx") const;

    // Embedding maps and cutting ------------------------------------------------------------------

    /// The origin {0} in n dimensions (no generators), n >= 1.
    static Zonotope origin(int64_t n);

    /// The zonotope in N dimensions whose state dims[i] is state i of this one and zero elsewhere
    /// (CORA's projectHighDim_); dims lists positions 0..N-1, a repeated one keeps the last.
    Zonotope project_high_dim(int64_t N, const std::vector<int64_t> &dims) const;

    /// The rotation by angle (radians) in the plane of the two states dims (0-based, different):
    /// the center and every generator turn by [cos -sin; sin cos] there. Exact in real numbers.
    Zonotope rotate(const std::vector<int64_t> &dims, double angle) const;

    /// An upper bound (...) of the distance from the center: the smaller of the sum of the
    /// generator lengths and the 2-norm of the radius of the box around the zonotope.
    Tensor ball_radius() const;

    /// The rank of the generators (singular values up to tol count as zero). Not a batch. tol
    /// default: the repository tolerance (docs/architecture.md; CORA's own default is 0).
    int64_t rank(Tol tol = std::nullopt) const;

    /// Whether the zonotope is also a set of the CORA type ("origin", "point", "interval",
    /// "capsule", ...), judged after dropping the zero generators. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// An enclosure of {(x' Q_i x)_i | x in Z}: Q[i] are the (n, n) matrices of the outputs. Its
    /// center and generators are those of CORA's quadMap (squares, then the mixed terms); with at
    /// most one nonzero Q a single box generator. (matZonotope entries of Q are not supported.)
    Zonotope quad_map(const std::vector<Tensor> &Q) const;

    /// An enclosure of {(x1' Q_i x2)_i | x1 in Z, x2 in Z2}.
    Zonotope quad_map(const Zonotope &Z2, const std::vector<Tensor> &Q) const;

    /// The two halves of the box around the zonotope cut at the center of coordinate N (0-based)
    /// (CORA's split(Z, N)), and the list for every coordinate (split(Z)). The pieces enclose Z.
    /// CORA indexes the nonzero generators of the box, so a flat coordinate shifts or breaks it.
    std::pair<Zonotope, Zonotope> split(int64_t N) const;
    std::vector<std::pair<Zonotope, Zonotope>> split() const;

    /// The two halves along generator N (0-based) of the zonotope reduced to at most max_order
    /// (CORA's split(Z, N, maxOrder)): centers c -+ g_N/2, that generator halved. They cover Z.
    std::pair<Zonotope, Zonotope> split(int64_t N, int max_order) const;

    /// The pieces cut off by a plane through the zonotope normal to dir (CORA's split(Z, dir)):
    /// the generators lose their share along dir, which becomes the one generator of the halves.
    /// Not a batch.
    std::pair<Zonotope, Zonotope> split(const Tensor &dir) const;

    /// As above for the direction aux_dir with the part along orig_dir removed (CORA's
    /// split(Z, origDir, auxDir)).
    std::pair<Zonotope, Zonotope> split(const Tensor &orig_dir, const Tensor &aux_dir) const;

    /// The pieces on the two sides of the plane a'x = d (CORA's split(Z, halfspace)): both halves
    /// of the direction split at that plane, or the zonotope alone if the plane misses it. Not a
    /// batch.
    std::vector<Zonotope> split(const Tensor &a, double d) const;

    /// The two halves along the generator g_j of largest sum_k |g_j' g_k| (CORA's splitFirstGen,
    /// which passes the index to a split by coordinate; CORA.cpp splits that generator). No
    /// generator: the zonotope twice. Not a batch.
    std::pair<Zonotope, Zonotope> split_first_gen() const;

    /// The two halves along the longest generator, centers c + g/2 first (CORA's splitLongestGen);
    /// no generator: the zonotope twice. Not a batch.
    std::pair<Zonotope, Zonotope> split_longest_gen() const;

    /// A zonotope inside this one with at most order * n generators (CORA's reduceUnderApprox),
    /// method "yang", "raghuraman" or "kochdumper". Not a batch.
    Zonotope reduce_under_approx(const std::string &method, double order) const;

    /// A zonotope that contains the union with the sets Zs (CORA's or): method "linprog"
    /// (default), "iterative" or "parallelotope". Not a batch.
    Zonotope unite(const std::vector<Zonotope> &Zs, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;
    Zonotope unite(const Zonotope &Z2, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;
    Zonotope unite(const Interval &I, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;
    Zonotope unite(const Tensor &p, const std::string &method = "linprog",
                   std::optional<int> order = std::nullopt) const;

    // Tensor images and measures -----------------------------------------------------------------

    /// The lists of tensor_multiplication, as CORA's options.list: perm (P, 3) the ordered triples
    /// of generators, comb (C, 3) the unordered ones (only its row count C is read: the number of
    /// generators of the result), map (P) the column in [0, C) that triple p adds to.
    struct TensorLists {
        std::vector<std::vector<int64_t>> perm, comb;
        std::vector<int64_t> map;
    };

    /// A zonotope (0, H) that encloses {sum_jkl M[i, j, k, l] x_j x_k x_l | x in Z} for a
    /// zonotope centered at the origin and a tensor M (n, n, n, n).
    Zonotope tensor_multiplication(const Tensor &M, const TensorLists &list) const;

    /// The same for a tensor in a zonotope {M_c + sum_i b_i M_i | |b|_inf <= 1} (M_c and the M_i
    /// third-order tensors): the Minkowski sum of the results for M_c and for every M_i.
    Zonotope tensor_multiplication_zono(const Tensor &M_center,
                                        const std::vector<Tensor> &M_generators,
                                        const TensorLists &list) const;

    /// The corners c + G s for every sign vector s in {-1, 1}^m, as rows (..., 2^m, n): they
    /// contain the vertices, so a convex set holds Z if it holds them. At most 30 generators.
    Tensor corners() const;

    /// The vertices c +- sum_j sign(s_i' g_j) g_j for the directions s_i, the rows of S_rows
    /// (k, n), as rows (..., 2k, n); a subset of the zonotope. Not a batch without S_rows.
    Tensor underapproximate() const;
    Tensor underapproximate(const Tensor &S_rows) const;

    /// The volume (...): method "exact" (default) is 2^n times the sum of |det| over the
    /// n-subsets of generators, "alamo" is a lower bound.
    Tensor volume(const std::string &method = "exact", int order = 5) const;

    /// The norm () of the point p (n) w.r.t. the zonotope centered at the origin (its
    /// center is ignored): min s with G beta = p, |beta|_inf <= s, by a linear program; infinity if
    /// p is not in the span of the generators. Not a batch.
    Tensor zonotope_norm(const Tensor &p) const;

    /// The norm and the minimizer beta (m) (an empty (0) if the norm is infinite); a
    /// warning if the center is not the origin, as the minimizer is then not valid.
    std::pair<Tensor, Tensor> zonotope_norm_minimizer(const Tensor &p) const;

  protected:
    int64_t dim_impl() const override;
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t N, Rng &rng) const override;
    Tensor rand_point_impl(int64_t N, Rng &rng, const std::string &type) const;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    std::vector<Outline> vertices_impl() const override;
    std::vector<std::vector<Point3>> vertices_3d_impl() const override;
    std::string display_impl() const override;

    // The generic operations of ContSet, which a zonotope answers by its own (defined beside them).
    Set translate_impl(const Tensor &v) const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;
    std::optional<std::vector<std::string>> compact_methods_impl() const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set reduce_impl(int order) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Tensor norm_impl(Tensor::Norm type, const std::string &method) const override;
    Set enclose_impl(const ContSet &S2) const override;

  private:
    // the zonotope of the given element rank, and the operators that keep it
    Zonotope(Tensor c, Tensor G, int64_t elem_rank);
    friend Zonotope operator*(double s, const Zonotope &Z);
    friend Zonotope operator+(const Zonotope &Z, const Tensor &v);
    friend Zonotope operator-(const Zonotope &Z, const Tensor &v);
    friend Zonotope operator-(const Zonotope &Z);

    Tensor c_, G_;
    int64_t elem_rank_ = 1;
};

// Operators: M * Z and matmul(M, Z) map (M @ Z), matmul(Z, M) is Z @ M; see the file docstring.
inline Zonotope operator*(const Tensor &M, const Zonotope &Z) { return Z.linear_map(M); }
inline Zonotope operator*(const Interval &M, const Zonotope &Z) { return Z.linear_map(M); }
inline Zonotope matmul(const Tensor &M, const Zonotope &Z) { return Z.linear_map(M); }
inline Zonotope matmul(const Zonotope &Z, const Tensor &M) { return Z.matmul_right(M); }
inline Zonotope operator*(const Zonotope &A, const Zonotope &B) { return A.matmul(B); }
inline Zonotope matmul(const Zonotope &A, const Zonotope &B) { return A.matmul(B); }
inline Zonotope operator*(const Zonotope &A, const Tensor &M) { return A.matmul_right(M); }
Zonotope operator*(double s, const Zonotope &Z);
inline Zonotope operator*(const Zonotope &Z, double s) { return s * Z; }
inline Zonotope operator+(const Zonotope &Z, const Zonotope &Z2) { return Z.plus(Z2); }
inline Zonotope operator+(const Zonotope &Z, const Interval &I) { return Z.plus(I); }
inline Zonotope operator+(const Interval &I, const Zonotope &Z) { return Z.plus(I); }
Zonotope operator+(const Zonotope &Z, const Tensor &v);
inline Zonotope operator+(const Tensor &v, const Zonotope &Z) { return Z + v; }
Zonotope operator-(const Zonotope &Z, const Tensor &v);
/// -Z as CORA's uminus: centre and generators negated, like ContSet::uminus.
Zonotope operator-(const Zonotope &Z);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
