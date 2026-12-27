// mat_exp - the exponential of interval matrices and matrix zonotopes, with remainders and powers
//
// An interval matrix is an Interval of matrix bounds (..., n, n), a matrix zonotope a Zonotope of
// matrix elements (Zonotope::matrix). The exponentials, remainders, dependent terms and powers of
// both serve the reachability of linear systems with uncertain matrices; they are free functions of
// the namespace cora::dynamics::mat_exp, one source file each.
//
// Syntax:
//           mat_exp::ExpmResult E = mat_exp::expm(A, max_order);
//           auto [square, H] = mat_exp::dependent_terms(A, r);
//
// See also: cora/sets/interval/interval.h, cora/sets/zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: the declarations of the matrix exponential functions; each file tags its CORA file
// CORALean: ContDynamics/LinearSys/MatExp/Operations/Expm.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics::mat_exp {
// Interval matrices -------------------------------------------------------------------------------

/// The result of expm: the enclosure of the series, the powers of A that were multiplied
/// (powers[k] is of order first_order + k) and the remainder box.
struct ExpmResult {
    /// The enclosure of the exponential of an interval matrix.
    sets::Interval enclosure;
    /// The powers of the matrix.
    std::vector<sets::Interval> powers;
    /// The first order of the powers that are stored.
    int64_t first_order;
    /// The remainder of the series.
    sets::Interval remainder;
};

/// The result of expm_mixed: the sum of the terms to the intermediate order, the rest of the
/// series, the powers of both parts (orders 1.. and intermediate_order + 1..) and the remainder.
struct ExpmMixedResult {
    /// The enclosure of the exponential of an interval matrix, independent of time.
    sets::Interval enclosure;
    /// The part of the enclosure from the rest of the series.
    sets::Interval enclosure_rest;
    /// The powers of the matrix.
    std::vector<sets::Interval> powers;
    /// The squared powers of the matrix.
    std::vector<sets::Interval> powers2;
    /// The remainder of the series.
    sets::Interval remainder;
};

/// The dependent terms of the Taylor series of exp(M r): {r^2 [M]^2 (exact), I + [M] r +
/// [M]^2 r^2 / 2 (the loop's H)}, each rebuilt from center and radius. A is square.
std::pair<sets::Interval, sets::Interval> dependent_terms(const sets::Interval &A, double r);

/// The remainder box [-W, W] of the Taylor series to order max_order: W = exp(|M|) - sum
/// |M|^i / i!; Inf where exp(|M|) is not a number. A is square.
sets::Interval exponential_remainder(const sets::Interval &A, int64_t max_order);

/// The powers [A]^i from order initial_order (default 1, A) to max_order, each the previous
/// times A from the right; powers[k] is of order initial_order + k.
std::vector<sets::Interval> powers(const sets::Interval &A, int64_t max_order);

/// The powers of an interval matrix up to the maximal order, from the initial order.
std::vector<sets::Interval> powers(const sets::Interval &A, int64_t max_order,
                                   int64_t initial_order, const sets::Interval &initial_power);

/// The enclosure of exp(M) over the set: the series to order max_order (default 10) with the
/// dependent terms of the second order and the remainder, at the step r = 1.
ExpmResult expm(const sets::Interval &A, int64_t max_order = 10);

/// The same with the step r != 0: the dependent terms of [A] / r at the step r.
ExpmResult expm(const sets::Interval &A, double r, int64_t max_order);

/// The series continued from initial_power = [A]^initial_order: its terms from that order on,
/// with the remainder (the lower ones are the caller's); r is not used.
ExpmResult expm(const sets::Interval &A, double r, int64_t max_order, int64_t initial_order,
                const sets::Interval &initial_power);

/// The enclosure of exp(M) with every power evaluated on its own, without the dependent terms
/// from order 0 with [A]^0 = I.
ExpmResult expm_independent(const sets::Interval &A, int64_t max_order);

/// The same continued from initial_power = [A]^initial_order, as expm does.
ExpmResult expm_independent(const sets::Interval &A, int64_t max_order, int64_t initial_order,
                            const sets::Interval &initial_power);

/// The series in two parts: the sum to intermediate_order >= 2 with the dependent terms, and the
/// rest of it up to max_order with the remainder.
ExpmMixedResult expm_mixed(const sets::Interval &A, double r, int64_t intermediate_order,
                           int64_t max_order);

/// The series in two parts with independent powers: the sum to intermediate_order >= 1, and the
/// rest of it up to max_order with the remainder.
ExpmMixedResult expm_independent_mixed(const sets::Interval &A, int64_t intermediate_order,
                                       int64_t max_order);

/// The exponential by one of several algorithms, for the order max_order: style 0 the Taylor
/// series, 1 Horner's scheme, 2 Horner on [A] / 2^p raised to the power 2^p. Nothing where the
/// norm is too large.
std::optional<sets::Interval> expm_taylor_horner_scaling(const sets::Interval &A, int64_t max_order,
                                                         int64_t style,
                                                         int64_t scaling_exponent = 1);

/// The same, and style 4: the enclosure of expm at the step 1.
std::optional<sets::Interval> expm_different_algorithms(const sets::Interval &A, int64_t max_order,
                                                        int64_t style,
                                                        int64_t scaling_exponent = 1);

/// The closed-form bound of the infinity norm of the exponential's remainder at time t, for
/// square A.
Tensor expm_norm_infinity(const sets::Interval &A, double t);

/// The bound of the absolute value of the matrix exponential of an interval matrix at time t.
Tensor expm_absolute_bound(const sets::Interval &A, double t);


// Matrix zonotopes -------------------------------------------------------------------------------

/// The result of expm_mixed of a matrix zonotope: the terms to the intermediate order, the rest
/// of the series, the powers of orders 1 to the intermediate order, those of the second part and
/// the remainder box.
struct ZonotopeExpmMixedResult {
    /// The enclosure of the exponential of a matrix zonotope.
    sets::Zonotope enclosure;
    /// The part of the enclosure from the rest of the series.
    sets::Interval enclosure_rest;
    /// The powers of the matrix zonotope.
    std::vector<sets::Zonotope> powers;
    /// The squared powers of the matrix zonotope.
    std::vector<sets::Interval> powers2;
    /// The remainder of the series.
    sets::Interval remainder;
};

/// The result of expm_one_param: the matrix zonotope of the Taylor terms, the remainder box, the
/// powers (powers[k] of order k + 1, a generator per power of the parameter) and, with an input,
/// the zonotope of the input terms.
struct ExpmOneParamResult {
    /// The enclosure of the exponential of a matrix zonotope.
    sets::Zonotope enclosure;
    /// The remainder of the series.
    sets::Interval remainder;
    /// The powers of the matrix zonotope.
    std::vector<sets::Zonotope> powers;
    /// The part of the enclosure that holds the constant input.
    std::optional<sets::Zonotope> constant_input;
};

/// The terms of the Taylor series of exp(M r) that depend on one another, of a square matrix
/// zonotope A: (r^2 M^2, I + M r + M^2 r^2 / 2), each an enclosure over the set.
std::pair<sets::Zonotope, sets::Zonotope> dependent_terms(const sets::Zonotope &A, double r);

/// The power A^k of a square matrix zonotope: the identity for k = 0, A for k = 1, else ((A A) A)
/// ... with k factors, every product Zonotope::matmul.
sets::Zonotope matrix_power(const sets::Zonotope &A, int64_t exponent);

/// The powers A^i for i = initial_order (the first entry) to max_order, each the previous one
/// times A from the right; the first is A (initial_order 1) or initial_power. A is square.
std::vector<sets::Zonotope> powers(const sets::Zonotope &A, int64_t max_order);

/// The powers of a matrix zonotope up to the maximal order, from the initial order.
std::vector<sets::Zonotope> powers(const sets::Zonotope &A, int64_t max_order,
                                   int64_t initial_order, const sets::Zonotope &initial_power);

/// An enclosure of exp(M) over the set: expm_independent.
sets::Zonotope expm(const sets::Zonotope &A, int64_t max_order = 10);

/// The series to max_order with every power evaluated on its own, plus the remainder box of the
/// interval matrix of the set.
sets::Zonotope expm_independent(const sets::Zonotope &A, int64_t max_order);

/// The series in two parts with independent powers: I + sum A^i / i! to intermediate_order >= 1
/// as a matrix zonotope, the rest up to max_order as interval matrices.
ZonotopeExpmMixedResult expm_independent_mixed(const sets::Zonotope &A, int64_t intermediate_order,
                                               int64_t max_order);

/// The series in two parts: the terms to intermediate_order >= 2 as a matrix zonotope (with the
/// dependent terms of the step r > 0) and the rest up to max_order as interval matrices.
ZonotopeExpmMixedResult expm_mixed(const sets::Zonotope &A, double r, int64_t intermediate_order,
                                   int64_t max_order);

/// The Taylor series of exp(M r) to max_order for the matrices C + b G_1 of a set with one
/// generator (Althoff and Dolan, ACC 2012), with the remainder box beside it.
ExpmOneParamResult expm_one_param(const sets::Zonotope &A, double r, int64_t max_order,
                                  const std::optional<sets::Zonotope> &u_trans = std::nullopt);


// Matrix polytopes (Polytope::matrix), their sums with the extreme vertices ----------------------

/// The two parts of the exponential of a matrix polytope.
struct PolytopeExpmMixedResult {
    /// The sum of the series to the intermediate order, a matrix polytope.
    sets::Polytope enclosure;
    /// The rest of the series, an interval matrix.
    sets::Interval remainder;
};

/// The power A^k of a square matrix polytope: the identity for 0, A for 1, else the products of
/// the vertices, left to right.
sets::Polytope matrix_power(const sets::Polytope &A, int64_t exponent);

/// The enclosure of exp(M) over a square matrix polytope: as expm_independent.
sets::Polytope expm(const sets::Polytope &A, int64_t max_order = 10);

/// The Taylor series to max_order with the remainder box of the interval matrix.
sets::Polytope expm_independent(const sets::Polytope &A, int64_t max_order);

/// The series in two parts: the matrix polytope of the sum to intermediate_order, and the interval
/// matrix of the rest of it up to max_order with the remainder.
PolytopeExpmMixedResult expm_independent_mixed(const sets::Polytope &A, int64_t intermediate_order,
                                               int64_t max_order);

} // namespace cora::dynamics::mat_exp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
