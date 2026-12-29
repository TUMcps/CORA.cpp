// mat_zonotope - lean::MatZonotope: a matrix zonotope of exact values plus an error interval
//
// Syntax:
//           lean::MatZonotope A(mZ);
//           A.matmul(B).plus(C).transpose();
//           A.gather();
//
// Values:
//           the matrices C + sum_i b_i G_i of exact values (a list of generator matrices) and an
//           interval matrix E that the sound float operations add; together they enclose the real
//           result
//
// Crossing:
//           gather() returns the nominal part as a matrix cora::sets::Zonotope and the error as an
//           interval, exactly or throws
//
// See also: lean/zonotope.h, lean/interval_matrix.h, lean/request.h, zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A matrix zonotope of exact values plus an error interval, computed by CORALean.
class MatZonotope {
  public:
    /// An exact matrix zonotope (empty error interval) in the current dtype, of a Zonotope::matrix.
    explicit MatZonotope(const cora::sets::Zonotope &A);

    /// The matrix zonotope of the center c, the generators G and the error interval E.
    MatZonotope(Tensor c, std::vector<Tensor> G, Interval E);

    /// The center (rows, cols), the generators (rows, cols each), the error interval (rows, cols).
    const Tensor &center() const noexcept { return c_; }

    /// The generators.
    const std::vector<Tensor> &generators() const noexcept { return G_; }

    /// The error interval.
    const Interval &error() const noexcept { return E_; }

    /// The center as the oracle returns it, and the interval enclosure of the set (the error
    /// interval included).
    Tensor center_value() const;

    /// The interval matrix around the matrix zonotope.
    Interval interval_matrix() const;

    /// The sum and the product with another matrix zonotope (CORA's plus and mtimes).
    MatZonotope plus(const MatZonotope &B) const;

    /// The matrix product with another matrix zonotope.
    MatZonotope matmul(const MatZonotope &B) const;

    /// The transpose, and the power A^k of a square set (the identity for 0).
    MatZonotope transpose() const;

    /// The power of the matrix zonotope.
    MatZonotope matrix_power(int64_t exponent) const;

    /// The power P A^k: the initial power P times A, k times from the right.
    MatZonotope powers(const MatZonotope &P, int64_t k) const;

    /// The enclosure of exp(A) of a square set (CORA's expm calls expmInd): the Taylor series to
    /// max_order and a remainder interval from a bound of the norm, coarser than CORA's.
    MatZonotope expm(int64_t max_order) const;

    /// The exponential of the matrix zonotope, to the maximal order, with independent terms.
    MatZonotope expm_independent(int64_t max_order) const;

    /// CORA.cpp's series with the remainder at the end (`matZonotope.expmSum`).
    MatZonotope expm_sum(int64_t max_order) const;

    /// The series split at `order` (`matZonotope.expmIndMixedSum`): the matrix zonotope part and
    /// the interval matrix of the tail.
    std::pair<MatZonotope, Interval> expm_split(int64_t order, int64_t max_order) const;

    /// CORA.cpp's expm_mixed at the step r (`matZonotope.expmMixedSum`): the matrix zonotope of
    /// the terms up to `order` and the interval matrix of the rest.
    std::pair<MatZonotope, Interval> expm_mixed_sum(double r, int64_t order,
                                                    int64_t max_order) const;

    /// An upper bound of the norm "1", "inf" or "fro" of every matrix of the set; `steps` tunes the
    /// square root of the Frobenius norm (CORA has no such argument).
    double norm(const std::string &type, int64_t steps = 20) const;

    /// Whether the stacked set is the point or the origin ("point", "origin"), exactly.
    bool representsa(const std::string &type, double tol = 0) const;

    /// The corner matrices (2^h of them, with repeats) and the interval that encloses their
    /// rounding.
    MatrixVertices vertices() const;

    /// CORA's reduce(mZ, "girard", order) as it is meant to run: the stacked set reduced by
    /// Girard's method to the order and unstacked (CORALean's Zonotope.reduceMat).
    MatZonotope reduce(int64_t order) const;
    /// Whether every matrix of M is in the set, as the oracle certifies it: true is certain,
    /// false refutes nothing (a set that is not full-dimensional is never certified).
    bool contains(const std::vector<Tensor> &M) const;
    /// The set of the stacked matrices (column by column) as a zonotope.
    Zonotope zonotope() const;

    /// The nominal part as a matrix cora::sets::Zonotope and the error as a cora::sets::Interval
    /// (exact).
    std::pair<cora::sets::Zonotope, cora::sets::Interval> gather() const;

    /// A zonotope as an n x 1 matrix zonotope (`zonotope.matZonotope`).
    static MatZonotope from_zonotope(const Zonotope &Z);

    /// The matrix zonotope as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The matrix zonotope of a JSON value of the wire format of the oracle.
    static MatZonotope from_json(const std::string &dtype, const Json &j);

  private:
    Tensor c_;
    std::vector<Tensor> G_;
    Interval E_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
