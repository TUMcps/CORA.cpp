// interval_matrix - lean::IntervalMatrix, an interval matrix of exact values, and its oracle ops
//
// Syntax:
//           lean::IntervalMatrix A(lean::Interval(inf, sup));
//           A.exact_square();
//
// Values:
//           the bounds are exact; an operation returns what the oracle proves to enclose the real
//           result (outward rounded); a number or a matrix is a point of the dtype
//
// Options:
//           CORA's option names; `tol` is a plain number; `steps` tunes the square root of the
//           Frobenius norm (CORA has no such argument)
//
// See also: lean/interval.h, lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// The result of vertices: the corner matrices and an interval E that encloses the rounding errors.
struct MatrixVertices {
    /// The vertices of the interval matrix.
    std::vector<Tensor> V;
    /// The error of the vertices.
    Interval E;
};

class MatZonotope;

/// An interval matrix of exact values, and its operations of the oracle.
class IntervalMatrix {
  public:
    /// The interval matrix of the bounds, an Interval of shape (r, c).
    explicit IntervalMatrix(Interval bounds) : bounds_(std::move(bounds)) {}

    /// The bounds of the interval matrix, as an Interval.
    const Interval &interval() const noexcept { return bounds_; }


    // Matrices of the set ----------------------------------------------------------------------

    /// The entrywise largest absolute value, the lower bound matrix, the upper bound matrix and
    /// the radius matrix.
    Tensor abs() const;

    /// The lower bound of the interval matrix.
    Tensor infimum() const;

    /// The upper bound of the interval matrix.
    Tensor supremum() const;

    /// The radius of the interval matrix.
    Tensor rad() const;

    /// The center, bracketed: an interval matrix of the lower and the upper end.
    Interval center() const;

    /// Whether M is in the set, as the oracle decides: true is certain.
    bool contains(const Tensor &M, double tol = 0) const;

    /// The sum with another interval matrix.
    Interval plus(const Interval &B) const;

    /// Whether the entries stacked into a vector are a set of the type (emptySet, point or
    /// origin), as the oracle decides: true is certain.
    bool representsa(const std::string &type, double tol = 0) const;

    /// The corner matrices (2^(m n), at most 2^20, repetitions kept) and an interval E that
    /// encloses the rounding errors.
    MatrixVertices vertices() const;

    /// An upper bound of the volume of the interval matrix as a set of its entries.
    double volume() const;

    /// The same set as a matrix zonotope (CORALean's Zonotope.ofIntervalMat).
    MatZonotope mat_zonotope() const;

    // Squares, powers and products -------------------------------------------------------------

    /// The exact square, the pair of r^2 [A]^2 and I + [A] r + [A]^2 r^2 / 2 (the dependent terms).
    Interval exact_square() const;

    /// The dependent terms of the interval matrix for the radius r.
    std::pair<Interval, Interval> dependent_terms(double r) const;

    /// The power with k factors, and the product with another interval matrix.
    Interval matrix_power(int64_t exponent) const;

    /// The product with an interval matrix B.
    Interval matmul(const Interval &B) const;

    /// The power of order k + 1 from the initial power P: P * A^k, the factors from the right.
    Interval powers(const Interval &P, int64_t k) const;

    /// The enclosure of exp(A) of a square set: the Taylor series to max_order and a remainder
    /// from a bound of the norm (coarser than CORA's exponentialRemainder).
    Interval expm_independent(int64_t max_order) const;

    /// CORA.cpp's series with the exponential remainder (`intervalMatrix.expmSum`).
    Interval expm_sum(int64_t max_order) const;

    /// CORA.cpp's series with dependent second-order terms (`intervalMatrix.expmDependent`).
    Interval expm_dependent(int64_t max_order) const;

    /// CORA.cpp's Taylor, Horner and scaling and squaring enclosures
    /// (`intervalMatrix.expmSeries`), none where the series does not converge.
    std::optional<Interval> expm_series(int64_t max_order, int64_t style, int64_t scaling) const;

    /// The two parts of the series split at `order`: independent or dependent terms
    /// (`intervalMatrix.expmIndMixedSum`, `expmMixedSum`).
    std::pair<Interval, Interval> expm_split(bool dependent, int64_t order,
                                             int64_t max_order) const;

    /// [-W, W] with W >= e^|A| - sum_{i <= max_order} |A|^i / i! (CORA's exponentialRemainder),
    /// e^|A| by scaling and squaring; none where no halving count below 128 exists.
    std::optional<Interval> exponential_remainder(int64_t max_order) const;


    // Norms --------------------------------------------------------------------------------------

    /// An upper bound of the infinity norm, and of the norm of type 1, "inf" or "fro".
    double infinity_norm() const;

    /// A bound of the norm of the interval matrix.
    double norm(const std::string &type, int64_t steps = 20) const;

    /// CORA.cpp's bound of the infinity norm of exp(M t) - exp(C t), C the center
    /// (`intervalMatrix.expmNormInf`).
    double expm_norm_infinity(double t) const;

  private:
    Interval bounds_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
