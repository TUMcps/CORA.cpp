// interval - the class of intervals and interval matrices
//
//           I = {x | inf <= x <= sup}
//
// Batch first, as PyTorch (#163): an interval has the bounds (batch..., n), an interval matrix
// (Interval::matrix) the bounds (batch..., r, c). Its products, square and norms are methods here,
// its exponential is in linear_sys/mat_exp. In a matrix operation an interval is the column (n, 1).
// Points are (..., n), scalar results (batch...). An empty member is flagged in empty_mask(), its
// bounds keep n. Immutable: every operation returns a new interval.
//
// Syntax:
//           Interval I(inf, sup);
//           Interval A = Interval::matrix(inf, sup);
//           Interval A = Interval::from_center_delta(center, delta);
//           Interval I = Interval::empty(n);
//           Interval I = Interval::origin(n);
//           Interval I = Interval::unbounded(n);
//           Interval I = Interval::enclose_points(points);
//           Interval I = S.interval();
//
// Inputs:
//           inf - lower bounds (batch..., n) of an interval, (batch..., r, c) of an interval matrix
//           sup - upper bounds (batch..., n) or (batch..., r, c), of the shape of inf, with inf <=
//             sup
//           center - center of an interval matrix (batch..., r, c)
//           delta - radius of an interval matrix up to its sign (batch..., r, c), of the shape of
//             center
//           n - the dimension: n >= 0 for empty and unbounded, n >= 1 for origin
//           points - points, one per row (batch..., N, n), N >= 1
//           S - a set of dimension n, of any class
//
// Outputs:
//           I - the interval with the bounds inf and sup; the empty interval of dimension n; the
//             interval {0}; the interval (-Inf, Inf)^n; the tightest interval enclosure of the
//             points; the tightest interval enclosure of S
//           A - the interval matrix with the bounds inf and sup; the one with the bounds center -
//             |delta| and center + |delta|
//
// Operators:
//           I + I2, I + v, I + s, I - I2, I - v, v - I, -I, +I, s * I, M * I, I * M, I * I2
//           (matmul), I / s, I <= I2, I < I2
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/interval.m
// CORA: matrixSet/@intervalMatrix/intervalMatrix.m
// CORA: matrixSet/@intervalMatrix/interval.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class Taylm;

class Capsule;
class ConPolyZono;
class Ellipsoid;
class Polytope;
class SpectraShadow;
class Zonotope;

/// The interval {x | inf <= x <= sup} of a lower and an upper bound, batched, or an interval
/// matrix.
class Interval : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor inf_;        ///< the lower bounds (batch..., elem...)
    Tensor sup_;        ///< the upper bounds (batch..., elem...)
    int elem_rank_ = 1; ///< the element dims: 1 a vector interval, 2 an interval matrix

  public:
    /// The class id of Interval.
    static constexpr ClassId kClassId = ClassId::interval;


    // Construction --------------------------------------------------------------------------------

    /// The interval of the bounds inf <= sup, (batch..., n).
    Interval(Tensor inf, Tensor sup);

    /// The interval matrix of the bounds inf <= sup, (batch..., r, c).
    static Interval matrix(Tensor inf, Tensor sup);

    /// The interval of tensors of the shape (elem...), such as images (3, H, W), with the bounds
    /// (batch..., elem...). It is the interval of the vectors of their entries and remembers the
    /// shape (ContSet::tensor_shape); of the rank 2 it is an interval matrix.
    static Interval tensor(const Tensor &inf, const Tensor &sup, const Shape &shape);


    // Basic ---------------------------------------------------------------------------------------

    /// The lower and the upper bounds, (batch..., elem...).
    const Tensor &inf() const noexcept { return inf_; }

    /// The upper bound sup (batch..., elem...).
    const Tensor &sup() const noexcept { return sup_; }

    /// The rank of the elements (1 for an interval, 2 for an interval matrix), their shape and the
    /// batch shape.
    int64_t elem_rank() const noexcept { return elem_rank_; }

    /// The shape of the batch of intervals, () for one interval.
    Shape batch_shape() const;

    /// Whether the interval is empty; for a batch, whether every member is (empty_mask() says
    /// which).
    bool is_empty() const { return empty_.all(); }


    // Conversions ---------------------------------------------------------------------------------

    /// The capsule that holds the interval: the segment runs along a widest edge through the center
    /// and the ball covers the half-widths of the other edges. Not empty, not an interval matrix.
    Capsule capsule() const;

    /// The interval as a constrained polynomial zonotope: the zonotope of the interval with one
    /// generator per side, each on a factor of its own, no constraint. Not empty, not an interval
    /// matrix.
    ConPolyZono con_poly_zono() const;

    /// The ellipsoid of least volume around the interval ("outer"): its center and Q = k diag(r^2)
    /// for the k nonzero radii r, widened to 5e-3; or the one of greatest volume inside it
    /// ("inner"), Q = diag(r^2).
    Ellipsoid ellipsoid(const std::string &method = "outer") const;

    /// The polytope of the halfspaces x <= sup and -x <= -inf, without the rows of an infinite
    /// offset; the empty interval gives the empty polytope. An interval matrix is
    /// Error::wrong_value.
    Polytope polytope() const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;

    /// The zonotope with the center c and the generators diag(r), r the radius reaching both ends
    /// from c; the generators of zero radius are dropped (those of zero radius in every member of
    /// a batch).
    Zonotope zonotope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The image of the elementwise absolute value: [max(0, inf, -sup), max(-inf, sup)].
    Interval abs() const;

    /// The image under the function, elementwise: an interval hull of the images of the bounds.
    /// acos, asin, atanh need the bounds in [-1, 1] and acosh at least 1, else
    /// Error::out_of_domain.
    Interval acos() const;

    /// The inverse hyperbolic cosine of the interval, as an enclosing interval.
    Interval acosh() const;

    /// The coordinates as affine models (Taylm::affine); of the options only opt_method "int";
    /// name, "bnb", "bnbAdv", eps and tolerance raise Error::not_supported, see affine.cpp.
    std::vector<Taylm> affine(const std::optional<std::string> &name = std::nullopt,
                              const std::string &opt_method = "int",
                              std::optional<double> eps = std::nullopt,
                              Tol tolerance = std::nullopt) const;

    /// The arcsine of the interval, as an enclosing interval.
    Interval asin() const;

    /// The inverse hyperbolic sine of the interval, as an enclosing interval.
    Interval asinh() const;

    /// A copy with the entries at the indices replaced by the values, see assign.cpp.
    Interval assign(const std::vector<int64_t> &indices, const Interval &values,
                    int axis = -1) const;

    /// The arctangent of the interval, as an enclosing interval.
    Interval atan() const;

    /// The hull of atan2(y, x) at the four corners, y from this interval and x from I2, where the
    /// interval misses the branch cut of atan2; [-pi, pi] (rounded up) where it meets it.
    Interval atan2(const Interval &I2) const;

    /// The inverse hyperbolic tangent of the interval, as an enclosing interval.
    Interval atanh() const;

    /// The radius of the ball around the center that encloses the interval: the 2-norm of the
    /// half-widths over all entries, (batch...).
    Tensor ball_radius() const;

    /// The point (..., n) where the ray start + s dir, s >= 0, leaves the interval; dir and start
    /// are (..., n), start defaults to the center. An unbounded ray ends at +-Inf in the
    /// coordinates of dir.
    Tensor boundary_point(const Tensor &dir,
                          const std::optional<Tensor> &start = std::nullopt) const;

    /// The Cartesian product: the coordinates of two intervals joined, or the rows of two interval
    /// matrices of one row side by side; an empty operand returns the other. A point p (..., m)
    /// is the interval [p, p].
    Interval cart_prod(const Interval &I2) const;

    /// The Cartesian product with a point, as an interval.
    Interval cart_prod(const Tensor &p) const;

    /// The Cartesian product of a point and an interval, as an interval.
    static Interval cart_prod(const Tensor &p, const Interval &I);

    /// The intervals joined along dim (1: stacked, 2: side by side); intervals are columns, so dim
    /// 1 joins intervals into an interval.
    static Interval cat(int dim, const std::vector<Interval> &Is);

    /// The center (inf + sup) / 2 of the shape of the bounds; NaN in an unbounded coordinate, the
    /// origin for the whole space. ContSet::center() gives the same.
    Tensor center() const;

    /// Whether the point p (..., n), or the matrix p (..., r, c) of an interval matrix, is in
    /// the interval, exactly; a given tol enlarges every entry. A mask of the batch shape,
    /// false for an empty member.
    Mask contains(const Tensor &p, Tol tol = std::nullopt) const;

    /// The same with a method, "exact" or "approx" (both answer exactly).
    Mask contains(const Tensor &p, const std::string &method, Tol tol = std::nullopt) const;

    /// The hull of the two intervals; an empty operand returns the other.
    Interval convex_hull(const Interval &I2) const;

    /// The image under cos, by a case analysis of the multiples of 2 pi (not the interval of
    /// cos at the bounds), elementwise.
    Interval cos() const;

    /// The hyperbolic cosine of the interval, as an enclosing interval.
    Interval cosh() const;

    /// The matrix of bounds transposed (the bounds are real).
    Interval ctranspose() const;

    /// An interval (or a row) as the diagonal matrix with it on the k-th diagonal, a matrix as the
    /// interval of its k-th diagonal; off the diagonal the matrix is [0, 0].
    Interval diag(int64_t k = 0) const;

    using ContSet::dim;

    /// The rows (rc = 1) or the columns (rc = 2) of the elements; dim() is the rows, an interval
    /// has one column.
    int64_t dim(int rc) const;

    /// The derivative of order n of the Dirac delta on the interval, elementwise: [0, 0] where 0 is
    /// not in the interval, else infinite bounds as dirac.cpp lists them.
    Interval dirac(int64_t n = 0) const;

    /// The interval divided by a number d: the hull of the quotients of the bounds. d = 0 gives
    /// (-Inf, Inf); Error::out_of_domain if a quotient is NaN.
    Interval divide(double d) const;

    /// The shape of one element: (n) for vectors, (r, c) for matrices.
    Shape elem_shape() const;

    /// The empty interval of n dimensions: bounds (n), flagged empty.
    static Interval empty(int64_t n);

    /// The convex hull of the two intervals.
    Interval enclose(const Interval &I2) const;

    /// The tightest interval enclosure of the points (..., N, n): the minimum and maximum over the
    /// N points.
    static Interval enclose_points(const Tensor &points);

    /// The interval scaled by factor about its center: [c - r f, c + r f]. factor is a number or of
    /// the shape of the elements, nonnegative. An unbounded half-width stays unbounded for factor >
    /// 1 and is refused (Error::not_supported) for factor < 1.
    Interval enlarge(const Tensor &factor) const;

    /// The interval scaled about its center by one number for every coordinate.
    Interval enlarge(double factor) const;

    /// The interval matrix of the entrywise range of M M, M in the set: the exact square.
    Interval exact_square() const;

    /// The exponential of the interval, as an enclosing interval.
    Interval exp() const;

    /// The interval matrix C +- |D|, entrywise [C - |D|, C + |D|];
    /// C and D are matrices (..., rows, cols) of one shape.
    static Interval from_center_delta(const Tensor &center, const Tensor &delta);

    /// A random interval: dimension (default that of center or max_radius,
    /// else 1..10), center (default U[-2, 2]), max_radius (default U[0, 10]).
    static Interval generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                    const std::optional<Tensor> &center = std::nullopt,
                                    const std::optional<Tensor> &max_radius = std::nullopt);

    /// A random interval matrix: dimension {rows, cols}
    /// (default from center or max_radius, else 1..10 each), center 10 N(0, 1), radii 10 U[0, 1].
    static Interval generate_random_matrix(Rng &rng,
                                           std::optional<std::array<int64_t, 2>> dimension = {},
                                           const std::optional<Tensor> &center = std::nullopt,
                                           const std::optional<Tensor> &max_radius = std::nullopt);

    /// The points (N, n) of the uniform grid: segments values per coordinate (one number, or one
    /// per coordinate) from the infimum to the supremum, the center for one value or width zero;
    /// the first coordinate varies slowest. An interval matrix is Error::not_supported.
    Tensor grid_points(const std::vector<int64_t> &segments) const;

    /// (sup - inf) / 2, elementwise, of the shape of the bounds.
    Tensor half_width() const;

    /// The intervals joined side by side.
    static Interval horzcat(const std::vector<Interval> &Is);

    /// The lower bound.
    Tensor infimum() const;

    /// The largest absolute row sum of the matrices of the set, norm(abs(A), Inf), (batch...).
    Tensor infinity_norm() const;

    /// The intersection with I2: empty if the intervals are disjoint by more than eps.
    Interval intersect(const Interval &I2) const;

    /// The interval matrix [c - r, c + r] of the center c and the radius r: an interval matrix, an
    /// interval as its one column.
    Interval interval_matrix() const;

    /// Whether no bound is infinite (an empty interval is bounded): a mask of the batch shape.
    Mask is_bounded() const;

    /// Whether no coordinate has a width within tol of zero (as within_tol); false for an empty
    /// interval: a mask of the batch shape. tol default: the repository tolerance.
    Mask is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the intervals meet: per coordinate the bounds overlap, up to
    /// tol as within_tol; false if one is empty. With a point p, whether p is in the interval. A
    /// mask of the batch shape. tol default: the repository tolerance.
    Mask is_intersecting(const Interval &I2, Tol tol = std::nullopt) const;

    /// Whether each member intersects the interval I2, by the method.
    Mask is_intersecting(const Interval &I2, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(I2, tol);
    }

    /// Whether each member intersects the point p.
    Mask is_intersecting(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether each member intersects the point p, by the method.
    Mask is_intersecting(const Tensor &p, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(p, tol);
    }

    /// Whether the elements are a single entry (MATLAB's isscalar of the bounds).
    bool is_scalar() const;

    /// Whether the intervals have the same bounds, up to tol as within_tol; infinite bounds must
    /// agree exactly. Intervals of different shape are not equal. A point p is the interval [p, p].
    /// A mask of the batch shape (two empty members are equal). tol default: repository tolerance.
    Mask isequal(const Interval &I2, Tol tol = std::nullopt) const;

    /// Whether each member equals the point p.
    Mask isequal(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether a bound of any member is NaN.
    bool isnan() const;

    /// The Kronecker product, as the hull of the products at the corners.
    Interval kron(const Interval &I2) const;

    /// The Kronecker product of the interval and a matrix B.
    Interval kron(const Tensor &B) const;

    /// The Kronecker product of a matrix A and an interval.
    static Interval kron(const Tensor &A, const Interval &I);

    /// The largest size of the elements, 0 if one is 0 (MATLAB's length).
    int64_t length() const;

    /// Whether this interval lies strictly in I2 (I < I2): inf2 < inf and sup < sup2.
    bool less(const Interval &I2) const;

    /// Whether this interval lies in I2 (I <= I2): inf2 <= inf and sup <= sup2 everywhere.
    bool less_equal(const Interval &I2) const;

    /// The interval in n dimensions with coordinate dims[j] (0-based) the j-th coordinate of this
    /// interval and (-Inf, Inf) elsewhere; a repeated entry of dims keeps the last. An empty
    /// interval is Error::not_supported.
    Interval lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M * I enclosed by its interval hull: the center maps by M, the radius by |M|.
    Interval linear_map(const Tensor &M) const;

    /// The image under log, elementwise: [log(inf), log(sup)]; log(0) is -Inf, and a negative
    /// bound is Error::out_of_domain.
    Interval log() const;

    /// The matrix polytope of the corner matrices of an interval matrix: the same set. Not a batch.
    Polytope mat_polytope() const;

    /// [A] [B] by the sum of the hulls of the corner products, and [A] M for a matrix of numbers
    /// (M [A] is linear_map). An interval is the column (n, 1);
    /// an interval B gives an interval.
    Interval matmul(const Interval &B) const;

    /// The matrix product of an interval matrix and a matrix M.
    Interval matmul(const Tensor &M) const;

    /// The k-th power of a square interval matrix: the identity for k = 0, else
    /// the product A (A (... A)) of k factors, each entry the sum of the corner hulls. A 1 x 1
    /// base too: sound but looser than the exact power, which power() gives.
    Interval matrix_power(int64_t exponent) const;

    /// The elementwise larger (smaller) of two intervals: [max(inf, inf2), max(sup, sup2)]. Y is an
    /// interval or any set (its interval enclosure), or a number or array of the shape of the
    /// bounds. Without an argument, the upper (lower) bound.
    Interval max(const ContSet &Y) const;

    /// The elementwise maximum with a point Y, as an interval.
    Interval max(const Tensor &Y) const;

    /// The largest value of the interval in each coordinate.
    Tensor max() const;

    /// The elementwise minimum with a set Y, as an interval.
    Interval min(const ContSet &Y) const;

    /// The elementwise minimum with a point Y, as an interval.
    Interval min(const Tensor &Y) const;

    /// The smallest value of the interval in each coordinate.
    Tensor min() const;

    /// The Minkowski difference {x | x + S in I}: [inf - inf2, sup - sup2] for an interval S, a
    /// shift for a point, the support function for another set. An empty difference is the empty
    /// interval.
    Interval mink_diff(const Interval &S) const;

    /// The Minkowski difference with a point p.
    Interval mink_diff(const Tensor &p) const;

    /// The Minkowski difference with a set S, by the method.
    Interval mink_diff(const ContSet &S,
                       const std::optional<std::string> &method = std::nullopt) const;

    /// The difference of two intervals, [inf - sup2, sup - inf2]; with a point v, the interval
    /// shifted by -v, and v - I the interval [v - sup, v - inf].
    Interval minus(const Interval &I2) const;

    /// The interval shifted by -v.
    Interval minus(const Tensor &v) const;

    /// The interval -I + v for a point v.
    static Interval minus(const Tensor &v, const Interval &I);

    /// The norm (batch...) of the largest member: type two is the 2-norm of max(|inf|, |sup|) of an
    /// interval (Error::wrong_value for a matrix), else the norm of |center| +
    /// half_width (one, inf, fro); -Inf for an empty interval.
    Tensor norm(Tensor::Norm type = Tensor::Norm::two, const std::string &method = "ub") const;

    /// The origin {0} in n dimensions, n >= 1, bounds (n).
    static Interval origin(int64_t n);

    /// The intervals of the equal grid cut: splits per coordinate, splits^n intervals in the order
    /// of nested loops (the first coordinate slowest), neighbours touching or overlapping.
    std::vector<Interval> partition(int64_t splits) const;

    /// The Minkowski sum: the bounds add.
    Interval plus(const Interval &I2) const;

    /// The elementwise power: the exponent is a number, numbers of the shape of
    /// the bounds or an interval; integer exponents take the hull of the end powers.
    Interval power(double exponent) const;

    /// The interval raised to the power of a number, as an enclosing interval.
    Interval power(const Tensor &exponent) const;

    /// The interval raised to the power of an interval, as an enclosing interval.
    Interval power(const Interval &exponent) const;

    /// A point raised to the power of an interval, as an enclosing interval.
    static Interval power(const Tensor &base, const Interval &exponent);

    /// The product of the rows (dim 1, a row result) or the columns (dim 2, a column) of an
    /// interval matrix, folded from the last factor; default dim: 1, or 2 for a row.
    Interval prod(std::optional<int> dim = std::nullopt) const;

    /// The interval in N dimensions with coordinate proj[j] (0-based) the j-th coordinate of this
    /// interval and [0, 0] elsewhere; the empty interval stays empty.
    Interval project_high_dim(int64_t N, const std::vector<int64_t> &proj) const;

    /// The interval enclosure of the image of the quadratic map x -> (x' Q_i x)_i over this
    /// interval; with I2, x1' Q_i x2 for x1 in this interval and x2 in I2.
    Interval quad_map(const std::vector<Tensor> &Q) const;

    /// The image under the quadratic map with the matrices Q and a second interval I2.
    Interval quad_map(const Interval &I2, const std::vector<Tensor> &Q) const;

    using ContSet::rand_point;

    /// num_samples random points (..., num_samples, n) or matrices (..., num_samples, r, c):
    /// "standard" or "uniform" between the bounds; "extreme" different vertices, then points of the
    /// boundary, of a matrix every entry at a bound; "gaussian" of a single vector interval.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;

    /// The entrywise quotient: an interval over numbers, numbers over an interval, or an interval
    /// over an interval (I .* (1 ./ D)). Error::out_of_domain over [0, 0] or a NaN quotient.
    Interval rdivide(const Tensor &denominator) const;

    /// The elementwise quotient by an interval.
    Interval rdivide(const Interval &denominator) const;

    /// The elementwise quotient of a point by an interval.
    static Interval rdivide(const Tensor &numerator, const Interval &denominator);

    /// The interval itself, for any order of at least 1.
    Interval reduce(int order = 1) const;

    /// Whether the interval is also a set of the type: "origin", "point",
    /// "emptySet", "fullspace", "interval", "zonotope", "capsule", ... ; for a batch whether all
    /// members are. tol default: the repository tolerance. Not a returned set: convert instead.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The entries of the bounds as a vector or matrix of the shape, row-major.
    Interval reshape(const Shape &shape) const;

    /// The bounds rounded to digits decimals; type
    /// "significant" is refused (Error::not_supported).
    Interval round(int64_t digits = 0, const std::string &type = "decimals") const;

    /// The hull of the sign of the bounds: [sign(inf), sign(sup)].
    Interval sign() const;

    /// The image under sin, as cos(I - pi/2) (the case analysis of cos), and
    /// sinh: [sinh(inf), sinh(sup)].
    Interval sin() const;

    /// The hyperbolic sine of the interval, as an enclosing interval.
    Interval sinh() const;

    /// The two halves of the interval cut at the center of coordinate n (0-based): the lower half
    /// has the center as upper bound there, the upper half as lower bound.
    std::pair<Interval, Interval> split(int64_t n) const;

    /// The image under sqrt and tanh: [f(inf), f(sup)] (both increase); sqrt needs inf >= 0, else
    /// Error::out_of_domain.
    Interval sqrt() const;

    /// A batch of intervals of one dimension (and batch shape) as one.
    static Interval stack(const std::vector<Interval> &Is);

    /// The sum of the entries along dim (1: down the rows, a row result; 2: along the columns, a
    /// column result); default: 1, or 2 for a single row. The bounds add.
    Interval sum(std::optional<int> dim = std::nullopt) const;

    /// The upper bound.
    Tensor supremum() const;

    /// The entries (rows, columns) at the indices, see take.cpp.
    Interval take(const std::vector<int64_t> &indices, int axis = -1) const;

    /// The image under tan: [tan(inf), tan(sup)] where the interval is narrower than pi and does
    /// not reach past a pole, else (-Inf, Inf).
    Interval tan() const;

    /// The hyperbolic tangent of the interval, as an enclosing interval.
    Interval tanh() const;

    /// The entrywise product with an interval or with numbers (I .* F): the hull of the
    /// corner products, a corner 0 * Inf taken as 0; the operands broadcast (a 1 x 1 factor is a
    /// scalar).
    Interval times(const Interval &I2) const;

    /// The interval scaled coordinate by coordinate by the factor.
    Interval times(const Tensor &factor) const;

    /// The matrix of bounds transposed (the same as ctranspose for real bounds).
    Interval transpose() const;

    /// The lower (upper) triangular part of an interval matrix from the k-th diagonal on, k >= 0;
    /// the other entries are [0, 0].
    Interval tril(int64_t K = 0) const;

    /// The upper triangular part of an interval matrix from the K-th diagonal.
    Interval triu(int64_t K = 0) const;

    /// The negated interval [-sup, -inf].
    Interval uminus() const;

    /// The interval (-Inf, Inf)^n of n dimensions.
    static Interval unbounded(int64_t n);

    /// The tightest interval enclosure of this and I2; an empty operand returns the other. With
    /// a point p, the interval grown to contain p.
    Interval unite(const Interval &I2) const;

    /// The union with a point, as an interval.
    Interval unite(const Tensor &p) const;

    /// The interval itself.
    Interval uplus() const;

    /// The intervals stacked; they agree in the
    /// columns.
    static Interval vertcat(const std::vector<Interval> &Is);

    /// The distinct matrices with every entry at an end of its interval, one (K, rows, cols) tensor
    /// per batch member (the batch flattened); at most 20
    /// entries.
    std::vector<Tensor> vertex_matrices() const;

    /// The volume of the interval, (batch...): the product of the widths, 0 for an empty or a
    /// degenerate interval.
    Tensor volume() const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    int64_t dim_impl() const override { return inf_.size(-elem_rank_); }
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override { return *this; }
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
    Tensor volume_impl(const std::string &, int) const override { return volume(); }
    Tensor boundary_point_impl(const Tensor &dir, const Tensor &start) const override {
        return boundary_point(dir, start);
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;

    // The generic ContSet operations, which an interval answers by its own (defined beside them).
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set vectors_impl() const override;
    int64_t entries_impl() const override {
        return elem_rank_ == 2 ? inf_.size(-2) * inf_.size(-1) : dim_impl();
    }
    bool matrix_storage_impl(const Shape &shape) override;
    Set reduce_impl(int order) const override;
    // maps, translations and scalings
    Set linear_map_impl(const Tensor &M) const override;
    Set translate_impl(const Tensor &v) const override;
    Set enlarge_impl(const Tensor &factor) const override;
    Set uminus_impl() const override;
    Set compact_impl(const std::optional<std::string> &method, Tol tol) const override;
    Set uplus_impl() const override;
    Set times_impl(const Tensor &factor) const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    Set project_high_dim_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Tensor norm_impl(Tensor::Norm type, const std::string &method) const override;
    Set enclose_impl(const ContSet &S2) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    // the empty interval and the operators build results of the private parts
    friend Interval priv_empty(const Interval &like);
    friend Interval priv_join(const std::vector<Interval> &Is, int dim);
    friend Interval operator+(const Interval &I, const Tensor &v);
    friend Interval operator+(const Interval &I, double s);
    friend Interval operator*(double s, const Interval &I);

    /// The interval of the bounds with elements of rank elem_rank and the empty members `empty`.
    Interval(Tensor inf, Tensor sup, int elem_rank, EmptyMask empty);

    /// The interval of new bounds of the shape of this one's: its element rank and empty members.
    Interval with(Tensor inf, Tensor sup) const;

    /// The interval with the bounds broadcast to elements of the shape `full` (broadcast_elements).
    Interval broadcast_to_elements(const Shape &full) const;

    /// The interval of the bounds of an operation on this one and I2, with the empty members and
    /// the shape of the elements of both.
    Interval of_both(const Interval &I2, Tensor inf, Tensor sup) const;

    /// The bounds as matrices: an interval (..., n) is the column (..., n, 1).
    Tensor inf_matrix() const { return elem_rank_ == 1 ? inf_.expand_dims(-1) : inf_; }
    Tensor sup_matrix() const { return elem_rank_ == 1 ? sup_.expand_dims(-1) : sup_; }

    /// The result of a matrix operation on matrix bounds (..., r, c): an interval again if this one
    /// is an interval and c is 1, else an interval matrix; the empty members of this one.
    Interval from_matrix_bounds(Tensor inf, Tensor sup) const;
};


// Operators ---------------------------------------------------------------------------------------

// Operators: add, translate, scale, map (M * I) and multiply interval matrices (matmul).
Interval operator+(const Interval &I, const Interval &I2);

/// The sum of an interval and a point.
Interval operator+(const Interval &I, const Tensor &v);

/// The sum of a point and an interval.
Interval operator+(const Tensor &v, const Interval &I);

/// The sum of an interval and a number.
Interval operator+(const Interval &I, double s);

/// The sum of a number and an interval.
Interval operator+(double s, const Interval &I);

/// The difference of two intervals.
Interval operator-(const Interval &I, const Interval &I2);

/// The difference of an interval and a point.
Interval operator-(const Interval &I, const Tensor &v);

/// The difference of an interval and a number.
Interval operator-(const Interval &I, double s);

/// The difference of a number and an interval.
Interval operator-(double s, const Interval &I);

/// The difference of a point and an interval.
Interval operator-(const Tensor &v, const Interval &I);

/// The interval divided by a number.
Interval operator/(const Interval &I, double d);

/// Whether the interval I lies in the interval I2.
bool operator<=(const Interval &I, const Interval &I2);

/// Whether the interval I lies in the interior of the interval I2.
bool operator<(const Interval &I, const Interval &I2);

/// The interval scaled by the number s.
Interval operator*(double s, const Interval &I);

/// The interval scaled by the number s, from the right.
Interval operator*(const Interval &I, double s);

/// The negated interval.
Interval operator-(const Interval &I);

/// The interval itself.
Interval operator+(const Interval &I);

/// The product of a matrix and an interval.
Interval operator*(const Tensor &M, const Interval &I);

/// The product of an interval and a matrix.
Interval operator*(const Interval &I, const Tensor &M);

/// The product of two intervals.
Interval operator*(const Interval &I, const Interval &I2);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
