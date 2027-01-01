// times - the product of Taylor models
//
// The product (p + r)(q + s) = pq + p s + q r + r s: the terms of pq up to max_order stay, the
// higher ones, p s and q r (p and q bounded by the bounds of their monomials) and r s go to the
// remainder. The product with a number scales the coefficients and the remainder. The models must
// range over the same variables (Error::dimension_mismatch).
//
// Syntax:
//           T = A.times(B);
//           T = A.times(s);
//
// Inputs:
//           A - a Taylor model
//           B - a Taylor model over the same variables as A
//           s - the factor, a real number
//
// Outputs:
//           T - the product, a model over the variables of A
//
// See also: plus, power
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/times.m
// CORA: contSet/@taylm/mtimes.m
// CORA: contSet/@taylm/private/priv_compress.m
// CORA: contSet/@taylm/private/priv_mergeProperties.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = cora::detail::ScalarInterval;

/// The degree of a monomial.
int aux_degree(const Taylm::Monomial &m) {
    int d = 0;
    for (const int e : m) {
        d += e;
    }
    return d;
}

/// The range of the monomial over [-1, 1]^k: 1 for the constant, [0, 1] if all exponents are even,
/// else [-1, 1].
Bounds aux_monomial_range(const Taylm::Monomial &m) {
    // the constant monomial is the number 1
    if (aux_degree(m) == 0) {
        return {1.0, 1.0};
    }
    for (const int e : m) {
        if (e % 2 == 1) {
            return {-1.0, 1.0};
        }
    }
    return {0.0, 1.0};
}

/// The remainder that the cross terms of the remainders r and s with the bounds p and q of the
/// polynomial parts add to a product.
Bounds aux_cross_remainder(const std::array<double, 2> &p_bounds,
                           const std::array<double, 2> &q_bounds, const Bounds &r,
                           const Bounds &s) {
    const Bounds p = {p_bounds[0], p_bounds[1]}, q = {q_bounds[0], q_bounds[1]};
    Bounds rest = cora::detail::times_zero_inf(p, s);
    for (const Bounds &b :
         {cora::detail::times_zero_inf(q, r), cora::detail::times_zero_inf(r, s)}) {
        rest = rest + b;
    }
    return rest;
}

/// The polynomial product of the terms t1 and t2 into `out`; the terms above max_order are bounded
/// and moved to the remainder `rest`.
void aux_multiply_terms(std::map<Taylm::Monomial, double> &out,
                        const std::map<Taylm::Monomial, double> &t1,
                        const std::map<Taylm::Monomial, double> &t2, int max_order, Bounds &rest) {
    for (const auto &[m1, c1] : t1) {
        for (const auto &[m2, c2] : t2) {
            Taylm::Monomial m(m1);
            for (std::size_t i = 0; i < m.size(); ++i) {
                m[i] += m2[i];
            }
            if (aux_degree(m) <= max_order) {
                out[m] += c1 * c2;
            } else {
                rest =
                    rest + cora::detail::times_zero_inf(aux_monomial_range(m), {c1 * c2, c1 * c2});
            }
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::times are wrong.
void aux_check_inputs(int64_t vars, const Taylm &S) {
    if (!(vars == S.num_vars())) {
        CORA_FAIL(Error::dimension_mismatch, "the models have " + std::to_string(vars) + " and " +
                                                 std::to_string(S.num_vars()) + " variables");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Products ----------------------------------------------------------------------------------------

Taylm Taylm::times(const Taylm &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(vars_, S);
    }

    // 1. the product, of the larger order of the two
    const int order = std::max(max_order_, S.max_order_);
    Taylm out(vars_, order);
    // 2. the cross terms of the remainders with the bounds of the other polynomial part
    Bounds rest = aux_cross_remainder(polynomial_bounds(), S.polynomial_bounds(),
                                      {rem_lo_, rem_hi_}, {S.rem_lo_, S.rem_hi_});
    // 3. the polynomial product, the terms above max_order moved to the remainder
    aux_multiply_terms(out.terms_, terms_, S.terms_, order, rest);
    // 4. lower end of the remainder
    out.rem_lo_ = rest.lo;
    // 5. upper end
    out.rem_hi_ = rest.hi;
    // 6. the product
    return out;
}

Taylm Taylm::times(double s) const {
    // check inputs
    InputChecks checks;

    // 1. the scaled model starts as this model
    Taylm out = *this;
    // 2. every coefficient scales
    for (auto &term : out.terms_) {
        term.second *= s;
    }
    // 3. the remainder scales: its ends swap for a negative number
    const Bounds b = cora::detail::times_zero_inf({rem_lo_, rem_hi_}, {s, s});
    // 4. the lower end of the remainder
    out.rem_lo_ = b.lo;
    // 5. the upper end
    out.rem_hi_ = b.hi;
    // 6. the scaled model
    return out;
}


// The bound of the polynomial part ----------------------------------------------------------------

std::array<double, 2> Taylm::polynomial_bounds() const {
    // check inputs
    InputChecks checks;

    // 1. the sum of the ranges of the terms
    Bounds sum = {0.0, 0.0};
    // 2. each term adds its range
    for (const auto &[m, c] : terms_) {
        sum = sum + cora::detail::times_zero_inf(aux_monomial_range(m), {c, c});
    }
    // 3. the bounds of the polynomial part
    return {sum.lo, sum.hi};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
