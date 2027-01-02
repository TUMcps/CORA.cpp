// priv - the private helpers of the zonotope operations
//
// Not for callers of the class: the operations that mix zonotopes with other sets use them.
//
// Syntax:
//           Tensor Gs = priv_select_generators(G, columns);
//
// See also: zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {
// Identifiers of the generators -------------------------------------------------------------------

/// The access of the functions below to the identifiers of a zonotope.
class ZonotopeIds {
  public:
    using Ptr = std::shared_ptr<const std::vector<int64_t>>;
    static const Ptr &of(const Zonotope &Z) { return Z.id_; }
    static void set(Zonotope &Z, Ptr id) { Z.id_ = std::move(id); }
};

/// An identifier per generator of a result, or none where the generator gets a new one.
using IdList = std::vector<std::optional<int64_t>>;

// Each returns R; all but set and fresh leave it alone without ids on the sets it was made of.

/// The generators of R take the identifiers of the list; new ones where it has none, and from its
/// second use on for a repeated one.
Zonotope priv_set_ids(Zonotope R, const IdList &id);

/// Every generator of R gets a new identifier: no factor of R is tied.
Zonotope priv_fresh_ids(Zonotope R);

/// R with new identifiers if `tied`: the result of a set with identifiers whose factors are lost.
Zonotope priv_untied(Zonotope R, bool tied);

/// The generators of R are those of Z, one to one, with the same factors.
Zonotope priv_keep_ids(Zonotope R, const Zonotope &Z);

/// The first generators of R are those of Z, in order and with the same factors; the others new.
Zonotope priv_lead_ids(Zonotope R, const Zonotope &Z);

/// The identifiers of the generators of Z1, then new ones for those of Z2 (a set of two with ids).
ZonotopeIds::Ptr priv_joined_list(const Zonotope &Z1, const Zonotope &Z2);

/// The generators of R are those of Z1 (the same factors), then those of Z2 (new factors).
Zonotope priv_joined_ids(Zonotope R, const Zonotope &Z1, const Zonotope &Z2);

/// Generator k of R is generator source[k] of Z (the same factor); new where source[k] < 0 or
/// past the end of source.
Zonotope priv_source_ids(Zonotope R, const Zonotope &Z, const std::vector<int64_t> &source);

/// The first q generators of R (default: all) are copies of generators of Z, each of another one,
/// in any order; they keep its identifier, the others get new ones.
Zonotope priv_copied_ids(Zonotope R, const Zonotope &Z, int64_t q = -1);

/// The same for the generators k of R with copied[k].
Zonotope priv_copied_ids(Zonotope R, const Zonotope &Z, const std::vector<char> &copied);

/// Generator k < common of R is tied to generator k of Z1 and of Z2 if their identifiers agree;
/// all others are new.
Zonotope priv_paired_ids(Zonotope R, const Zonotope &Z1, const Zonotope &Z2, int64_t common);

/// New identifiers for R if Z has identifiers and R has none (the result of an own method).
Zonotope priv_require_ids(Zonotope R, const Zonotope &Z);

/// Per row of A (h, n) whether it equals that row of B (h, n).
std::vector<char> priv_same_rows(const Tensor &A, const Tensor &B);

/// The zonotope of the kept generators of Z, then those of the box around the others.
Zonotope priv_kept_and_box(const Zonotope &Z, const Tensor &kept, const Tensor &box);


// Helpers -----------------------------------------------------------------------------------------

/// The given generators of G along `axis`, in that order; none is allowed: the rows of
/// (..., m, n) by default, the columns of (..., n, m) with axis -1.
Tensor priv_select_generators(const Tensor &G, const std::vector<int64_t> &columns, int axis = -2);


/// The number of singular values of the generators (rows, (h, n)) above tol times the largest.
int64_t priv_zonotope_relative_rank(const Tensor &G, double tol);

/// Whether the generators (rows, (h, n)) span the space up to the relative tolerance tol.
bool priv_zonotope_full_dim_tolerance(const Tensor &G, double tol);


// Under-approximation -----------------------------------------------------------------------------

/// The methods of Zonotope::reduce_under_approx that solve a program or cluster
/// (priv_under_approx): a zonotope inside Z with at most order * n generators.
Zonotope priv_under_scale(const Zonotope &Z, double order);
Zonotope priv_under_box_lp(const Zonotope &Z, double order);
Zonotope priv_under_box_cone(const Zonotope &Z, double order);
Zonotope priv_under_box_wetzlinger(const Zonotope &Z, double order);
Zonotope priv_under_cluster(const Zonotope &Z, double order);
Zonotope priv_under_sadraddini(const Zonotope &Z, double order);


// Strip gains -------------------------------------------------------------------------------------

/// The gain "svd" or "radius" of Zonotope::intersect_strip: of least size, by a semidefinite
/// program (priv_gain_sdp).
Tensor priv_gain_sdp(const Zonotope &Z, const Tensor &C, const Tensor &phi,
                     const std::string &gain);


// Checks ------------------------------------------------------------------------------------------

/// Raises where is_intersecting refuses a call: a method other than "exact" and "approx", or a
/// batch (a linear program per pair); c and other are the centers of the two sets.
void priv_check_intersecting(const std::string &method, const Tensor &c, const Tensor &other);

/// Raises Error::dimension_mismatch unless the interval I has the dimension of Z; with
/// `vector_zonotope` false (Z is a matrix zonotope) it always raises.
void priv_check_box(const Zonotope &Z, const Interval &I, bool vector_zonotope = true);

/// Raises Error::dimension_mismatch unless the zonotopes Z and S have one dimension.
void priv_check_zonotopes(const Zonotope &Z, const Zonotope &S);

/// The same for points p (..., n) of a set of center c (..., n): p must have n coordinates.
void priv_check_intersecting_points(const std::string &method, const Tensor &c, const Tensor &p);

/// The generators (..., keep + r, r) after Girard's reduction of the rows G (..., m, r): the keep
/// generators of the largest score ||g||_1 - ||g||_inf, then a box generator per dimension.
Tensor priv_girard_generators(const Tensor &G, int64_t keep);

/// The shape of the batch of `like` followed by (rows, cols).
Shape priv_batch_shape(const Tensor &like, int64_t rows, int64_t cols);

/// One output of a quadratic map: its center (..., 1, 1) and a row of generators (..., 1, width).
using QuadRow = std::pair<Tensor, Tensor>;

/// The output of the single map from M = [c G]' Q [c G] (..., N+1, N+1): the center is M(0,0) plus
/// the halved squares, which are the first N generators, then the strictly lower triangle of M + M'
/// in the order of MATLAB's column-major vector.
QuadRow priv_quad_map_single_row(const Tensor &M, int64_t N);

/// The zonotope of the union by linear program: the iterative enclosure with unit generators scaled
/// and the center moved, by a linear program, to cover every set along its facet normals.
Zonotope priv_union_linprog(const Zonotope &iterative,
                            const std::function<Tensor(const Tensor &)> &support);

/// The union by the containment conditions of Sadraddini and Tedrake (priv_union_tedrake.cpp).
Zonotope priv_union_tedrake(const Zonotope &iterative, const std::vector<Zonotope> &sets);


/// The zonotope of a point p (..., n, 1): center p and no generator.
Zonotope priv_zonotope_of_point(const Tensor &p);


// Searches ----------------------------------------------------------------------------------------

/// Whether the zonotope contains the zonotope or ellipsoid S, by "sampling", "sampling:primal",
/// "sampling:dual" or "opt": false is certain, true only says that no counterexample was found.
bool priv_containment_search(const Zonotope &Z, const methods::ContainsOperand &S,
                             const std::string &search, Rng &rng, std::optional<int64_t> max_eval,
                             double tol);

/// The zonotope of the interval I (finite, not empty, no batch) with the radius rounded up: it
/// encloses I, which Interval::zonotope() can miss by a rounding.
Zonotope priv_zonotope_around(const Interval &I);

/// Whether the generators of Z have at most one entry beyond tol each:
/// Z is a box; of a batch, every member.
bool priv_is_box(const Zonotope &Z, double tol);

/// What is wrong with the matrices Q of a quadratic map of sets of dimension n, or an empty text if
/// nothing.
std::string priv_quad_map_problem(const std::vector<Tensor> &Q, int64_t n);

/// What is wrong with the matrices T[i][k] and the index lists of a cubic map of sets of dimension
/// n, or an empty text if nothing.
std::string priv_cubic_map_problem(const std::vector<std::vector<Tensor>> &T,
                                   const std::vector<std::vector<int64_t>> &ind, int64_t n);

/// Why the strips |C x - y| <= phi (C (k, n), phi and y (k)) of a set of dimension n, a gain
/// (n, k) or the matrices of an observer are refused by intersect_strip, if they are.
void priv_check_strip(int64_t n, const Tensor &C, const Tensor &phi, const Tensor &y);
void priv_check_gain(int64_t n, const Tensor &C, const Tensor &lambda);
void priv_check_observer(int64_t n, const Zonotope::StripObserver &aux);

/// The gain "normGen" of intersect_strip: G G' C' (C G G' C' + diag(phi^2))^-1 (phi a column).
Tensor priv_gain_norm_gen(const Zonotope &Z, const Tensor &C, const Tensor &phi);

/// The gain "alamo-volume" of intersect_strip for one strip (C (1, n), phi a column) of a single
/// zonotope, the solution of a linear program.
Tensor priv_gain_alamo_volume(const Zonotope &Z, const Tensor &C, const Tensor &phi);

/// The n-subsets of {0, ..., total - 1} in lexicographic order, produced in blocks:
/// next(count) returns up to `count` subsets as one flat list, empty when done.
class Combinations {
  public:
    Combinations(int64_t total, int64_t n);
    std::vector<int64_t> next(int64_t count);

  private:
    int64_t total_, n_;
    std::vector<int64_t> current_;
    bool done_ = false;
};

/// The matrices of the columns G(:, members(b, :)) for every row b of members (B, n) (indices as
/// values of G's dtype): G (..., r, m) gives (..., B, r, n).
Tensor priv_column_subsets(const Tensor &G, const Tensor &members);

/// |det| of the matrices P (..., n, n), by the diagonal of R of a QR factorization: (..., 1, 1).
Tensor priv_abs_det(const Tensor &P);


// Reductions --------------------------------------------------------------------------------------

/// Raises for generators whose products overflow or vanish (an entry beyond 2^500, or all below
/// 2^-500): the determinants and pseudoinverses of a method would silently drop generators.
void priv_check_products(const Tensor &G);

/// The rows of the generators G (m, n) that are not zero.
Tensor priv_nonzero_generators(const Tensor &G);

/// The generators of G (m, n) that stay and those that are reduced to order `order`, as rows:
/// the nonzero ones, the picked ones of smallest Girard metric; none picked if there are at most
/// n * order of them.
std::pair<Tensor, Tensor> priv_picked_generators(const Tensor &G, int order);

/// The result of priv_scale_lp: the scale of every template generator, the distance and the matrix
/// T (ny x nx, row-major) with Gx = Gy T and row sums of |T| at most the scales. The solver's word.
struct ScaleResult {
    std::vector<double> scale;
    double distance = 0.0;
    std::vector<double> T;
};

/// The scales s of the n x ny template Gy (host, row-major) so that the zonotope with the n x nx
/// generators Gx lies in the one of Gy diag(s), minimal in length (hausdorff false) or in Hausdorff
/// distance (true, also the distance); none if the program has no optimal solution.
std::optional<ScaleResult> priv_scale_lp(const std::vector<double> &Gx,
                                         const std::vector<double> &Gy, int64_t n, bool hausdorff);

/// The zonotope with the generators of `girard`, a reduction of Z, scaled by priv_scale_lp, and the
/// distance. Checked (linprog_checked), also by 1 + 2^-40 (or 2^-32, 2^-24), the first that
/// priv_contains_witness proves to contain Z. None without a solution or a proof.
std::optional<std::pair<Zonotope, double>>
priv_scaled_template(const Zonotope &Z, const Zonotope &girard, bool hausdorff);

/// The point c + G'u of a zonotope (center c (n), generators G (m, n)) of largest Euclidean norm,
/// by the vertices (at most 24 generators).
Tensor priv_norm_exact(const Tensor &c, const Tensor &G);

/// An upper bound of the Euclidean norm of the points of the zonotope of center 0 and generators
/// G (m, n), by a semidefinite program: at most sqrt(pi / 2) times the largest norm.
double priv_norm_ub(const Tensor &G);

/// The d of that bound, one number per generator, with diag(d) - G G' psd up to rounding; its sum
/// is the square of the bound.
std::vector<double> priv_norm_ub_dual(const Tensor &G);

/// The centers (rem, n) of rem k-means clusters of the generators G (m, n), one per row.
Tensor priv_kmeans_filter(const Tensor &G, int64_t rem);

/// The result of priv_evaluate_rotations.
struct Rotation {
    int64_t axis;       ///< the plane of coordinates (axis, axis + 1), 0-based
    double improvement; ///< the relative reduction of the volume of the box of the points
    int direction;      ///< 1 or -1: the sign of the rotation angle
};

/// Which small rotation of the points V (N, n), in a plane of two neighbouring coordinates, shrinks
/// the box of the points most.
Rotation priv_evaluate_rotations(const Tensor &V, double delta_angle);

/// The indices of the k smallest values, the smallest first, a tie to the first.
std::vector<int64_t> priv_smallest(const std::vector<double> &values, int64_t k);

/// The indices in [0, count) that are not in ind, in order.
std::vector<int64_t> priv_complement(int64_t count, const std::vector<int64_t> &ind);

/// The generators diag(d) P (n, n) of the parallelotope with the directions P (n rows) that
/// contains the zonotope of the generators Gred (r, n): d is the sum of |Gred P^+| over the
/// generators.
Tensor priv_box_in_directions(const Tensor &P, const Tensor &Gred);

/// The rows of A, then those of B (either may have none).
Tensor priv_stack_rows(const Tensor &A, const Tensor &B);

/// The volume of P box(P^-1 Z) up to the factor 2^n for the matrices P (B, n, n) and the generators
/// G (n, m) of Z as columns: (B, 1, 1), infinity if P is singular.
Tensor priv_volume_scores(const Tensor &P, const Tensor &G);

/// The indices of the `length` longest columns of G (n, m), longest first.
Tensor priv_longest_generators(const Tensor &G, int length);

/// The n-subsets of the indices `longest`, one per row (number, n).
Tensor priv_subsets(const Tensor &longest, int64_t n);

/// The indices of the `length` subsets of largest |det| among the candidates (number, n, n); at
/// most `count` of them.
Tensor priv_largest_volumes(const Tensor &candidates, int length, int64_t count);

/// The `picks` subsets of the shortlist `best` of least volume, one per row (picks, n): the indices
/// of their generators; a tie goes to the first.
Tensor priv_least_volume(const Tensor &members, const Tensor &candidates, const Tensor &best,
                         const Tensor &G, int64_t picks);

/// A zonotope on the host: the center (n) and the generators (n x m, row-major).
struct HostZonotope {
    int64_t n = 0, m = 0;
    std::vector<double> c, G;
};

/// The values of a single (unbatched) zonotope on the host.
HostZonotope priv_host_zonotope(const Zonotope &Z);

/// Whether the direction y proves that no point of Z1 is within tol of a point of Z2 in every
/// coordinate.
bool priv_separates(const HostZonotope &Z1, const HostZonotope &Z2, double tol,
                    const std::vector<double> &y);

/// The norm of a point w.r.t. the generators of a zonotope and the coefficients that reach it.
struct ZonotopeNorm {
    double value = 0;              ///< s, or infinity if there is no beta
    std::vector<double> minimizer; ///< beta (m values); empty if the value is infinite
    std::vector<double> normal;    ///< y (n values) with y'p = s |G'y|_1, suggested; or empty
};

/// The norm of the point p (n values) w.r.t. the generators of Z (its center is ignored):
/// min s such that G beta = p, |beta|_inf <= s, by a linear program; infinity if there is none.
/// With check the value is at most s, proved exactly (the solver's where no bound is proved).
ZonotopeNorm priv_zonotope_norm_minimizer(const HostZonotope &Z, const std::vector<double> &p,
                                          bool check = false);

/// The value of priv_zonotope_norm_minimizer.
double priv_zonotope_norm(const HostZonotope &Z, const std::vector<double> &p);

/// What the exact test of is_intersecting asks its solver: the norm of c2 - c1 and the two
/// directions that may separate the sets.
struct PrivOverlap {
    double norm = 0;        ///< the norm of the difference of the centers, infinity if none
    std::vector<double> y1; ///< the normal of that program
    std::vector<double> y2; ///< the direction of the widest gap
};

/// The solver's suggestions for Z and S, S enlarged by tol: false is answered only where norm > 1
/// and priv_separates holds for y1 or y2.
PrivOverlap priv_overlap_certificate(const Zonotope &Z, const Zonotope &S, double tol);

/// Whether the zonotope `inner` lies in `outer` (plus tol in the norm of outer), by the
/// depth-first search over the vertices of `inner` (Kulmburg et al. 2024).
bool priv_containment_vertex_enumeration(const HostZonotope &inner, const HostZonotope &outer,
                                         double tol);

/// Per point, a column of p (n, N), 1 if c + G' b with |b| <= 1 and Ae b = be comes at most tol (a
/// distance beyond rounding, max norm) near it, G (m, n) one generator per row; by a program each.
std::vector<double> priv_generators_within(const Tensor &c, const Tensor &G,
                                           const std::vector<std::vector<double>> &Ae,
                                           const std::vector<double> &be, const Tensor &p,
                                           double tol);

double priv_containment_sadraddini_tedrake(const HostZonotope &inner, const HostZonotope &outer,
                                           const std::vector<double> &slack = {});

/// Whether the suggested [Gamma beta] (outer.m x (inner.m + 1), row-major), G_in = G_out Gamma and
/// c_in - c_out = G_out beta, proves that `inner` lies in `outer`, by priv_contains_zonotope on
/// lifted sets; false for any other matrix.
bool priv_contains_witness(const HostZonotope &outer, const HostZonotope &inner,
                           const std::vector<double> &Gamma);

/// The check of containment in directed rounding: a true proves that `inner` lies in `outer`
/// whatever the suggested right inverse H (outer.m x n, row-major) of its generators is; a false
/// proves nothing, NaN and overflow give false.
bool priv_contains_zonotope(const HostZonotope &outer, const HostZonotope &inner,
                            const std::vector<double> &H);

/// The two halves of Z along generator j (centers c -+ g_j/2, that generator halved): lower first.
/// A batch splits member by member.
std::pair<Zonotope, Zonotope> priv_split_generator(const Zonotope &Z, int64_t j);

/// Raises where tensor_multiplication refuses Z, M and list: the center is not the origin, M is
/// not a third-order tensor (n, n, n, n), or a list is not consistent.
void priv_check_tensor_multiplication(const Zonotope &Z, const Tensor &M,
                                      const Zonotope::TensorLists &list);

/// The zonotope (0, H) of the third-order tensor image for a checked input, batch-aware.
Zonotope priv_tensor_multiplication(const Zonotope &Z, const Tensor &M,
                                    const Zonotope::TensorLists &list);

/// The unit normals of the facets of a full-dimensional zonotope as rows (k, n), in the
/// order of the first half of the halfspaces; a single zonotope without zero generators.
Tensor priv_zonotope_facet_normals(const Zonotope &Z);

/// The n - 1 generators (0-based) behind each of these normals, as one flat list.
std::vector<int64_t> priv_zonotope_facet_columns(const Zonotope &Z);

/// The cross products of the generators whose unit vectors these normals are, as constant rows
/// (k, n), in the same order.
Tensor priv_zonotope_facet_crosses(const Zonotope &Z);

/// The inverse of A (n x n, by rows) by Gauss-Jordan elimination without pivoting, rounded and
/// not checked.
std::vector<std::vector<double>> priv_basis_inverse(std::vector<std::vector<double>> A);

/// The determinant of the k x k row-major matrix A (expansion along the first row, memoized).
double priv_zonotope_determinant(const std::vector<double> &A, int64_t k);

/// The cross product of the columns of the n x (n-1) row-major matrix Q: entry i is (-1)^i times
/// the determinant of Q without row i; its length is the (n-1)-volume of the columns.
std::vector<double> priv_zonotope_cross(const std::vector<double> &Q, int64_t n);

/// The subsets of k of the m generators in lexicographic order, as one flat list.
std::vector<int64_t> priv_zonotope_subsets(int64_t m, int64_t k);

/// Whether the single zonotope Z (without zero generators, spanning the space) contains each of the
/// points p (n, N) as columns, as 0/1 flags: certificates first, the linear program for the rest.
std::vector<double> priv_contains_points(const Zonotope &Z, const Tensor &p, double tol);

/// What the certificates of priv_contains_points say without the program, per point: 1 inside, 0
/// outside, -1 open.
std::vector<int8_t> priv_point_certificates(const Zonotope &Z, const Tensor &p, double tol);


// Containment -------------------------------------------------------------------------------------

/// How contains decides: by the dimension ("exact"), by the vertices, by the facets, or by the
/// sufficient test.
enum class ContainsRoute { exact, venum, polymax, approx };

/// The flags of the inner zonotopes in Z by an exact test at tolerance 0: the box, or the facets
/// (polymax, and "exact" where Z spans less than 4 dimensions); nothing where neither is taken.
std::optional<std::vector<double>> priv_contains_exactly(const Zonotope &Z,
                                                         const std::vector<HostZonotope> &inners,
                                                         ContainsRoute route);

/// The flags of the points (n, N) by the rounded routes: certificates and the linear program.
std::vector<double> priv_contains_points_rounded(const Zonotope &Z, const Tensor &p, double tol);

/// Whether Z holds the zonotope S by the rounded routes, up to tol; no proof.
bool priv_contains_set_rounded(const Zonotope &Z, const Zonotope &S, ContainsRoute route,
                               double tol);

/// Whether every generator of Z has at most one nonzero entry, decided exactly.
bool priv_is_axis_box(const HostZonotope &Z);

/// The finite point x (n) moved into the axis box Z, decided exactly: an entry outside
/// c_i -+ sum_k |G_ik| goes to the nearest double inside.
void priv_into_box(const HostZonotope &Z, std::vector<double> &x);

/// Per inner zonotope 1 if the box `outer` holds it, decided exactly.
std::vector<double> priv_contains_in_box(const HostZonotope &outer,
                                         const std::vector<HostZonotope> &inners);

/// Per inner zonotope 1 if `outer` holds it by its facet normals, decided exactly; a flat outer by
/// the equations of its span and the facets within it.
std::vector<double> priv_contains_in_facets(const HostZonotope &outer,
                                            const std::vector<HostZonotope> &inners);

/// The switch of the tests of priv_contains_points on this thread: false sends every point to the
/// linear program. True by default.
bool &priv_contains_certificates();

/// The halfspaces C x <= d (C (k, n), d (k, 1)) whose intersection is the single zonotope Z,
/// including a degenerate one, without the polytope class.
std::pair<Tensor, Tensor> priv_zonotope_halfspaces(const Zonotope &Z);

/// The halfspaces of a full-dimensional zonotope: its facet normals with both signs.
std::pair<Tensor, Tensor> priv_zonotope_halfspaces_full(const Zonotope &Z);

/// The halfspaces of a degenerate zonotope of center c (n, 1) and generators G (n, m), m >= 1.
std::pair<Tensor, Tensor> priv_zonotope_halfspaces_flat(const Tensor &c, const Tensor &G);

/// Zonotope::contains by the route of a method of the library, after its checks (contains.cpp).
Mask priv_contains_by(const Zonotope &Z, const methods::ContainsOperand &S, ContainsRoute route,
                      double tol);

/// Zonotope::mink_diff by the method of the library, proved where it is inner.
Zonotope priv_difference_by(const Zonotope &minuend, const Zonotope &subtrahend,
                            const std::string &method);

/// Zonotope::unite of the zonotopes `all` by the method of the library, proved to hold them.
Zonotope priv_unite_by(const std::vector<Zonotope> &all, const std::string &method,
                       std::optional<int> order);

/// Zonotope::intersect by the method of the library.
Zonotope priv_intersect_by(const Zonotope &Z1, const Zonotope &Z2, const std::string &method);

/// Zonotope::ellipsoid by the method of the library.
Ellipsoid priv_ellipsoid_by(const Zonotope &Z, const std::string &method);

/// Zonotope::enclose_points by maiga, or by stursberg in the principal axes.
Zonotope priv_enclose_points_by(const Tensor &points, bool principal);

/// Zonotope::polytope by the method of the library.
Polytope priv_polytope_by(const Zonotope &Z, const std::string &method);

/// Zonotope::intersect_strip with the gain of the method of the library.
Zonotope priv_strip_by(const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y,
                       const std::string &method);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
