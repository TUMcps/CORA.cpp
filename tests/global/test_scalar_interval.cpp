// test_scalar_interval - the host interval of doubles that the scalar interval arithmetics share
//
// The two corner products (IEEE, and 0 * Inf taken as 0), the hull's handling of equal and NaN
// corners, the square, the meet and the widening.

// Authors:       Claude Opus 5.5
// Written:       17-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the level-set and Taylor model code
// CORA.cpp: coracpp/global/scalar_interval
// PROPERTY: coracpp/global/scalar_interval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/exact_rational.h"
#include "global/scalar_interval.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

using cora::detail::ScalarInterval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

bool aux_is(const ScalarInterval &a, double lo, double hi) { return a.lo == lo && a.hi == hi; }

/// Sums, negation and the two products of ordinary intervals.
void arithmetic() {
    const ScalarInterval a{-1, 2}, b{3, 4};
    check(aux_is(a + b, 2, 6) && aux_is(a - b, -5, -1) && aux_is(-a, -2, 1), "sums and negation");
    check(aux_is(cora::detail::times(a, b), -4, 8), "times");
    check(aux_is(cora::detail::times_zero_inf(a, b), -4, 8), "times_zero_inf on finite bounds");
    check(aux_is(cora::detail::square(a), 0, 4) && aux_is(cora::detail::square(-b), 9, 16),
          "square");
    check(cora::detail::meet(a, b).empty() && aux_is(cora::detail::meet(a, {0, 5}), 0, 2), "meet");
    check(a.has_zero() && !b.has_zero() && a.center() == 0.5 && a.rad() == 1.5, "the measures");
}

/// 0 * Inf: NaN in times (the hull keeps a NaN first corner), 0 in times_zero_inf.
void zero_times_infinity() {
    const ScalarInterval zero{0, 0}, whole = ScalarInterval::whole();
    const ScalarInterval ieee = cora::detail::times(zero, whole);
    check(std::isnan(ieee.lo) && std::isnan(ieee.hi), "times: 0 * Inf is NaN");
    check(aux_is(cora::detail::times_zero_inf(zero, whole), 0, 0), "times_zero_inf: 0 * Inf is 0");
    const ScalarInterval w = cora::detail::widen({1, 2});
    check(w.lo < 1 && w.hi > 2 && w.lo == std::nextafter(1.0, -kInf), "widen by one ulp");
}

/// lo <= exact <= hi with at most one double between, by exact rational arithmetic.
void brackets(const cora::ExactRational &exact, double lo, double hi, const std::string &what) {
    using cora::ExactRational;
    const ExactRational below = ExactRational::from_double(lo),
                        above = ExactRational::from_double(hi);
    check(below <= exact && exact <= above, what + ": the ends hold the exact value");
    // exact results are not moved, others lie strictly between neighbours
    check(lo == hi || (std::nextafter(lo, kInf) == hi && !(exact <= below) && !(above <= exact)),
          what + ": neighbours");
}

/// The directed operations against exact arithmetic, over the range of the doubles.
void directed_rounding() {
    using cora::ExactRational;
    cora::Rng rng(11);
    const std::vector<double> m = rng.uniform(4000, -2.0, 2.0), e = rng.uniform(4000, -1.0, 1.0);
    for (std::size_t i = 0; i + 1 < m.size(); i += 2) {
        // pairs of like sizes, of far sizes, and products around the least double
        for (const double range : {3.0, 60.0, 500.0, 537.0}) {
            const double a = std::ldexp(m[i], int(range * e[i])),
                         b = std::ldexp(m[i + 1], int(range * e[i + 1]));
            const ExactRational x = ExactRational::from_double(a),
                                y = ExactRational::from_double(b);
            brackets(x + y, cora::detail::add_down(a, b), cora::detail::add_up(a, b), "sum");
            brackets(x - y, cora::detail::sub_down(a, b), cora::detail::sub_up(a, b), "difference");
            if (!std::isfinite(a * b)) {
                continue;
            }
            brackets(x * y, cora::detail::mul_down(a, b), cora::detail::mul_up(a, b), "product");
            if (range < 500 && b > 0) {
                const double q = cora::detail::div_down(a, b);
                const ExactRational above = ExactRational::from_double(std::nextafter(q, kInf));
                check(ExactRational::from_double(q) * y <= x && !(above * y <= x), "quotient");
            }
        }
    }
    // a tiny dividend, whose residual vanishes: the rounded quotient lies above the exact one
    const double a = 3 * 0x1p-1074, b = 1 + 0x1p-52, q = cora::detail::div_down(a, b);
    check(ExactRational::from_double(q) * ExactRational::from_double(b) <=
              ExactRational::from_double(a),
          "a tiny quotient");
    // products that vanish, and results out of range
    constexpr double kLeast = std::numeric_limits<double>::denorm_min();
    check(cora::detail::mul_up(1e-200, 1e-200) == kLeast, "a product below the least double, up");
    check(cora::detail::mul_down(1e-200, 1e-200) == 0, "and down");
    check(cora::detail::mul_down(-1e-200, 1e-200) == -kLeast, "a negative one, down");
    for (const double x : {cora::detail::add_up(1e308, 1e308), cora::detail::mul_down(1e200, 1e200),
                           cora::detail::add_down(kInf, 1), cora::detail::div_down(1, 0),
                           cora::detail::div_down(1, -1), cora::detail::mul_up(0, kInf)}) {
        check(std::isnan(x), "a result out of range is NaN");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    arithmetic();
    zero_times_infinity();
    directed_rounding();
    return test::finish("scalar interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
