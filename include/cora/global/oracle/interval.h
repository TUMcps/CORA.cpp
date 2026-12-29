// interval - lean::Interval: an interval or interval matrix of exact values, with oracle operations
//
// Syntax:
//           lean::Interval I(inf, sup);
//           lean::Interval J = I.plus(I2).sin();
//           J.gather();
//
// Values:
//           the bounds are exact; an operation returns the interval the oracle proves to enclose
//           the real result (outward rounded), so an interval has no separate error part
//
// Options:
//           CORA's option names, 0-based indices (as the oracle); `p` and `k` tune the elementary
//           functions (CORA has no such argument); `tol` is accepted at 0 only
//
// See also: lean/tensor.h, lean/zonotope.h, lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

class Zonotope;
struct Rounded;
struct Vertices;

/// An answer of the oracle: `value` as CORA's operation would answer, a proof when `proved`
/// (otherwise the oracle found none, which says nothing).
struct Certified {
    /// Whether the property holds.
    bool value;
    /// Whether CORALean proved it.
    bool proved;
};

/// An interval of lean values: inf <= x <= sup.
class Interval {
  public:
    /// The interval of the lower bound inf and the upper bound sup.
    Interval(Tensor inf, Tensor sup);

    /// The exact interval of a cora::sets::Interval (values in the current dtype).
    Interval(const cora::sets::Interval &I);

    /// The lower bound.
    const Tensor &inf() const noexcept { return inf_; }

    /// The upper bound.
    const Tensor &sup() const noexcept { return sup_; }

    /// The exact interval of double bounds (values in the current dtype).
    static Interval from(const cora::Tensor &inf, const cora::Tensor &sup);

    /// Back to double bounds; throws if a bound is not a double.
    std::pair<cora::Tensor, cora::Tensor> gather() const;
    /// The interval (the bounds a column (n, 1) here) as a cora::sets::Interval of vector bounds
    /// (n), and an interval matrix as a cora::sets::Interval::matrix (#163).
    cora::sets::Interval gather_box() const;

    /// The interval as an interval matrix of CORA.cpp.
    cora::sets::Interval gather_matrix() const;

    /// The interval as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The interval of a JSON value of the wire format of the oracle.
    static Interval from_json(const std::string &dtype, const Json &j);


    // Construction -----------------------------------------------------------------------------

    /// The empty set, the origin and the unbounded interval (CORA's Inf) in n dimensions.
    static Interval empty(int64_t n);

    /// The interval that holds only the origin.
    static Interval origin(int64_t n);

    /// The interval of n dimensions that is unbounded.
    static Interval unbounded(int64_t n);

    /// The interval enclosing the columns of `points`; the interval matrix [c - r, c + r].
    static Interval enclose_points(const Tensor &points);

    /// The interval matrix of a center c and a radius r.
    static Interval interval_matrix(const Tensor &c, const Tensor &r);


    // Elementwise ------------------------------------------------------------------------------

    /// The absolute value of the interval.
    Interval abs() const;

    /// The negated interval.
    Interval uminus() const;

    /// The interval itself, CORA's uplus.
    Interval uplus() const;

    /// The sign of the interval.
    Interval sign() const;
    /// CORA's sign, [sign inf, sign sup] (`interval.signCora`); `sign` is the oracle's own.
    Interval sign_cora() const;

    /// The interval rounded to integers.
    Interval round() const;

    /// The square root of the interval, enclosed with order p.
    Interval sqrt(int p = 20) const;
    /// CORA's sqrt of a nonnegative interval (`interval.sqrtCora`, p halvings); `sqrt` is the
    /// oracle's own.
    Interval sqrt_cora(int p = 20) const;

    /// The exponential of the interval, enclosed with order p.
    Interval exp(int p = 20) const;

    /// The sine of the interval, enclosed with order p.
    Interval sin(int p = 20) const;

    /// The cosine of the interval, enclosed with order p.
    Interval cos(int p = 20) const;

    /// CORA.cpp's cosine and sine from the machine's cosine at round-to-nearest
    /// (`interval.cosExtrema`, `sinExtrema`): dtype nearest only.
    Interval cos_extrema() const;

    /// The oracle's range of the sine over the interval, in CORA.cpp's order.
    Interval sin_extrema() const;

    /// The tangent of the interval, enclosed with order p.
    Interval tan(int p = 20) const;

    /// The hyperbolic sine of the interval, enclosed with order p.
    Interval sinh(int p = 20) const;

    /// The hyperbolic cosine of the interval, enclosed with order p.
    Interval cosh(int p = 20) const;

    /// The hyperbolic tangent of the interval, enclosed with order p.
    Interval tanh(int p = 20) const;

    /// The natural logarithm of the interval, enclosed with orders p and k.
    Interval log(int p = 20, int k = 20) const;

    /// The arcsine of the interval, enclosed with orders p and k.
    Interval asin(int p = 20, int k = 20) const;

    /// The arccosine of the interval, enclosed with orders p and k.
    Interval acos(int p = 20, int k = 20) const;

    /// The arctangent of the interval, enclosed with orders p and k.
    Interval atan(int p = 20, int k = 20) const;

    /// The inverse hyperbolic sine of the interval, enclosed with orders p and k.
    Interval asinh(int p = 20, int k = 20) const;

    /// The inverse hyperbolic cosine of the interval, enclosed with orders p and k.
    Interval acosh(int p = 20, int k = 20) const;

    /// The inverse hyperbolic tangent of the interval, enclosed with orders p and k.
    Interval atanh(int p = 20, int k = 20) const;
    // atan2 of two intervals
    Interval atan2(const Interval &I2, int p = 20, int k = 20) const;

    // Scaling, powers and quotients.
    Interval enlarge(double factor) const;

    /// The interval raised to an integer power.
    Interval power(int64_t exponent) const;

    /// The elementwise quotient by another interval.
    Interval rdivide(const Interval &I2) const;

    /// The interval divided by a number.
    Interval mrdivide(double d) const;


    // Arithmetic and set operations ------------------------------------------------------------

    /// The Minkowski sum with another interval.
    Interval plus(const Interval &I2) const;

    /// The difference of the interval and another one.
    Interval minus(const Interval &I2) const;

    /// The product of the interval and another one.
    Interval times(const Interval &I2) const;

    /// The union of the interval and another one, enclosed.
    Interval unite(const Interval &I2) const;

    /// The convex hull of the interval and another one.
    Interval convex_hull(const Interval &I2) const;

    /// The Minkowski difference of the interval and another one.
    Interval mink_diff(const Interval &I2) const;

    /// The inner difference of the interval and a zonotope, by its support along the axes; a bound
    /// that crosses is not made the empty set.
    Interval mink_diff(const Zonotope &Z) const;

    /// The elementwise minimum with another interval.
    Interval min(const Interval &I2) const;

    /// The elementwise maximum with another interval.
    Interval max(const Interval &I2) const;

    /// The intersection of the interval and another one.
    Interval intersect(const Interval &I2) const;

    /// The interval that encloses this one and another one.
    Interval enclose(const Interval &I2) const;

    /// The Cartesian product of the interval and another one.
    Interval cart_prod(const Interval &I2) const;

    /// M * I for a matrix M, or for an interval matrix [M]; I is an interval or an interval matrix.
    Interval linear_map(const Tensor &M) const;

    /// The image of the interval under a matrix M.
    Interval linear_map(const Interval &M) const;

    /// The enclosure of x' Q_i x over the interval, one row per matrix of Q.
    Interval quad_map(const std::vector<Tensor> &Q) const;

    /// The same in CORA.cpp's order (`interval.quadMapCora`): the interval enclosure of the
    /// quadratic map of the interval's zonotope.
    Interval quad_map_cora(const std::vector<Tensor> &Q) const;

    // Predicates (exact answers) ---------------------------------------------------------------

    /// Whether the interval is less than or equal to another interval.
    bool le(const Interval &I2, double tol = 0) const;

    /// Whether the interval is less than another interval.
    bool lt(const Interval &I2, double tol = 0) const;

    /// Whether the interval equals another one.
    bool isequal(const Interval &I2, double tol = 0) const;

    /// Whether the interval has a nonempty interior.
    bool is_full_dim(double tol = 0) const;

    /// Whether the interval is bounded.
    bool is_bounded(double tol = 0) const;

    /// type "emptySet", "point" or "origin".
    bool representsa(const std::string &type, double tol = 0) const;

    // Certified predicates: contains proves the containment, is_intersecting the disjointness ---

    /// Whether the interval contains another interval, with a certificate.
    Certified contains(const Interval &I2, double tol = 0) const;

    /// Whether the interval contains another set.
    Certified contains(const Zonotope &Z, double tol = 0) const;

    /// Whether the interval intersects another set.
    Certified is_intersecting(const Interval &I2, double tol = 0) const;

    /// Whether the interval intersects another set.
    Certified is_intersecting(const Zonotope &Z, double tol = 0) const;


    // Numbers ----------------------------------------------------------------------------------

    /// The center of the interval.
    Tensor center() const;

    /// The radius of the interval.
    Tensor rad() const;

    /// The lower bound as a tensor.
    Tensor infimum() const;

    /// The upper bound as a tensor.
    Tensor supremum() const;

    /// An upper bound (type 2, mode "ub") of the radius, the norm and the volume; the support
    /// function along `dir` (type "upper").
    double radius(int type = 2, const std::string &mode = "ub") const;

    /// A bound of the norm of the interval.
    double norm(int type = 2, const std::string &mode = "ub") const;

    /// The volume of the interval.
    double volume() const;

    /// The support function of the interval in the direction dir.
    double support_function(const Tensor &dir, const std::string &type = "upper") const;
    /// CORA's upper support function d'c + |d|'r (`interval.supportFuncCora`).
    double support_function_cora(const Tensor &dir) const;


    // Selection and reshaping ------------------------------------------------------------------

    /// The projection of the interval onto the dimensions dims.
    Interval project(const std::vector<int64_t> &dims) const;

    /// The interval lifted to N dimensions, its coordinates at the positions dims.
    Interval lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The interval in N dimensions with its coordinates at the positions dims.
    Interval project_high_dim(int64_t N, const std::vector<int64_t> &dims) const;

    /// The two halves of the interval.
    std::pair<Interval, Interval> split(int64_t dim) const;

    /// The interval partitioned into the given number of splits along the dimensions ind.
    Interval partition(int64_t splits, const std::vector<int64_t> &ind) const;

    /// The Dirac interval of n dimensions.
    Interval dirac(int64_t n) const;

    /// Where the ray from `start` along `dir` leaves the interval, nothing if it stays inside.
    std::optional<Interval> boundary_point(const Tensor &dir, const Tensor &start) const;

    /// The interval of the projection onto the hyperplane {x | c'x = d} for a unit normal c.
    Interval project_on_hyperplane(const Tensor &c, double d) const;


    // Matrices ---------------------------------------------------------------------------------

    /// The transpose of the interval matrix.
    Interval transpose() const;

    /// The conjugate transpose of the interval matrix.
    Interval ctranspose() const;

    /// The product of the entries of the interval.
    Interval prod() const;

    /// The diagonal of the interval matrix.
    Interval diag() const;

    /// The Kronecker product with another interval matrix.
    Interval kron(const Interval &I2) const;

    /// The horizontal concatenation with another interval matrix.
    Interval horzcat(const Interval &I2) const;

    /// The vertical concatenation with another interval matrix.
    Interval vertcat(const Interval &I2) const;

    /// The sum of the entries along a dimension.
    Interval sum(int dim) const;

    /// The concatenation with another interval matrix along a dimension.
    Interval cat(const Interval &I2, int dim) const;

    /// The power of a square interval matrix.
    Interval mpower(int64_t exponent) const;

    /// The lower triangular part of the interval matrix from the K-th diagonal.
    Interval tril(int64_t K = 0) const;

    /// The upper triangular part of the interval matrix from the K-th diagonal.
    Interval triu(int64_t K = 0) const;


    // Other classes ----------------------------------------------------------------------------

    /// Order reduction to `order` with method "girard" (an interval stays an interval).
    Interval reduce(int order, const std::string &method = "girard") const;

    /// The interval as a zonotope, and its 2^n corners with an error interval.
    Zonotope zonotope() const;

    /// The vertices of the interval.
    Vertices vertices() const;

  private:
    Tensor inf_, sup_;
};

/// The result of round_to: the rounded values and an interval enclosing x - value.
struct Rounded {
    /// The value of the result.
    Tensor value;
    /// The error that CORALean bounds the value by.
    Interval error;
};

/// The vertices of a set as columns of V, and an interval E that encloses the rounding errors.
struct Vertices {
    /// The vertices of the interval.
    Tensor V;
    /// The error of the vertices.
    Interval E;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
