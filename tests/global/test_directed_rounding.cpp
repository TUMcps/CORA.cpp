// test_directed_rounding - the directed operations of doubles against exact arithmetic
//
// Sums, differences, products and quotients rounded down and up over the range of the doubles,
// the results out of range and the widening of an interval.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the directed rounding of the scalar interval arithmetics
// CORA.cpp: coracpp/global/directed_rounding
// PROPERTY: coracpp/global/directed_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/directed_rounding.h"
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

/// widen moves each end to the neighbouring double.
void widening() {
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
    widening();
    directed_rounding();
    return test::finish("directed rounding");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
