// test_exact_rational - integers and rationals of any size, against known values and identities
//
// A double is read from its bits (0.1, a subnormal, -0, the infinities); fractions are in lowest
// terms; the arithmetic and the order are exact (1/3 + 1/6 = 1/2); floor and ceil round toward
// -inf and +inf; division of numbers of several limbs satisfies a = q b + r with |r| < |b| for
// seeded random operands; rat_up builds the numerator bit by bit (CORALean's ratUp at nearest).

// Authors:       Claude Opus 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/linprog_certify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/exact_rational.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

using cora::ExactInt;
using cora::ExactRational;
using cora::Rng;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// The fraction p / q of two small integers.
Q aux_frac(std::int64_t p, std::int64_t q) { return {ExactInt(p), ExactInt(q)}; }

/// A random integer of about `limbs` 32-bit limbs, of either sign.
ExactInt aux_random(Rng &rng, int limbs) {
    ExactInt x;
    for (int k = 0; k < limbs; ++k) {
        const auto limb = static_cast<std::int64_t>(rng.uniform(0.0, 4294967295.0));
        x = x.shl(32) + ExactInt(limb);
    }
    return rng.uniform(0.0, 1.0) < 0.5 ? -x : x;
}

/// Reading doubles: their bits, exactly.
void reading() {
    check(Q::from_double(0.1) == Q(ExactInt(3602879701896397), ExactInt::pow2(55)), "0.1 exactly");
    check(Q::from_double(-0.0).is_zero() && Q::from_double(0.0).is_zero(), "both zeros are 0");
    const double tiny = std::numeric_limits<double>::denorm_min();
    check(Q::from_double(tiny) == Q::pow2(-1074), "the least subnormal is 2^-1074");
    const double inf = std::numeric_limits<double>::infinity();
    check(Q::from_double(inf) == Q::pow2(1024) && Q::from_double(-inf) == -Q::pow2(1024),
          "the infinities are read as their bits denote: 2^1024");
    check(Q::from_double(1e300) > Q::from_double(1e299), "large doubles in order");
}

/// The arithmetic and the order of fractions.
void arithmetic() {
    check(aux_frac(6, 4) == aux_frac(3, 2) && aux_frac(3, -6) == aux_frac(-1, 2), "lowest terms");
    check(aux_frac(1, 3) + aux_frac(1, 6) == aux_frac(1, 2), "1/3 + 1/6 = 1/2");
    check(aux_frac(1, 3) - aux_frac(1, 2) == aux_frac(-1, 6), "1/3 - 1/2 = -1/6");
    check(aux_frac(2, 3) * aux_frac(9, 4) == aux_frac(3, 2), "2/3 * 9/4 = 3/2");
    check(aux_frac(2, 3) / aux_frac(-4, 9) == aux_frac(-3, 2), "2/3 / (-4/9) = -3/2");
    check(aux_frac(-5, 7).inverse() == aux_frac(-7, 5), "the inverse keeps the sign");
    check(aux_frac(1, 3) < aux_frac(1, 2) && aux_frac(-1, 2) < aux_frac(-1, 3), "the order");
    check(Q::from_double(0.1) + Q::from_double(0.2) != Q::from_double(0.3), "0.1 + 0.2 is not 0.3");
    check(aux_frac(7, 2).floor() == ExactInt(3) && aux_frac(-7, 2).floor() == ExactInt(-4) &&
              aux_frac(7, 2).ceil() == ExactInt(4) && aux_frac(-7, 2).ceil() == ExactInt(-3) &&
              aux_frac(4, 1).floor() == ExactInt(4),
          "floor and ceil");
    // numbers of several limbs: (2^100 + 1)(2^100 - 1) = 2^200 - 1
    const ExactInt big = ExactInt::pow2(100);
    check((big + ExactInt(1)) * (big - ExactInt(1)) == ExactInt::pow2(200) - ExactInt(1),
          "a product of several limbs");
    check(Q(ExactInt::pow2(200) - ExactInt(1), big - ExactInt(1)) ==
              Q(big + ExactInt(1), ExactInt(1)),
          "a quotient of several limbs, in lowest terms");
}

/// Division a = q b + r for random operands of several limbs.
void division() {
    Rng rng(11);
    bool ok = true;
    for (int k = 0; k < 200; ++k) {
        const ExactInt a = aux_random(rng, 1 + k % 7), b = aux_random(rng, 1 + k % 4);
        if (b.is_zero()) {
            continue;
        }
        ExactInt q, r;
        a.divmod(b, q, r);
        ok = ok && q * b + r == a && ExactInt::compare(r.abs(), b.abs()) < 0 &&
             (r.is_zero() || r.negative() == a.negative());
    }
    check(ok, "a = q b + r with |r| < |b| and r of the sign of a");
    const ExactInt g =
        ExactInt::gcd(ExactInt(12) * ExactInt::pow2(70), ExactInt(18) * ExactInt::pow2(65));
    check(g == ExactInt(6) * ExactInt::pow2(65), "gcd with factors 2");
}

/// rat_up: exact for numerators of at most 53 bits, the numerator built from its highest bit.
void rat_up() {
    check(aux_frac(1, 3).rat_up() == 1.0 / 3.0 && aux_frac(3, 4).rat_up() == 0.75,
          "small fractions");
    check(aux_frac(-1, 3).rat_up() == 0.0, "a negative numerator counts 0");
    // 2^54 + 3: 2^53 + 1 ties to 2^53, then 2^54 + 1 rounds to 2^54
    const Q odd(ExactInt::pow2(54) + ExactInt(3), ExactInt(1));
    check(odd.rat_up() == std::ldexp(1.0, 54), "the numerator rounded bit by bit");
    check(Q::pow2(-1074).rat_up() == 0.0, "2^-1074: the denominator overflows to inf");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    reading();
    arithmetic();
    division();
    rat_up();
    return test::finish("exact rational");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
