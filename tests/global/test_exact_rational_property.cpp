// test_exact_rational_property - the exact rationals against independent exact references
//
// The arithmetic of linprog_certify's checks. ExactSum and nearest_bits are compared with the
// fractions and the bit by bit sum. Seeded random small fractions are compared with
// 128-bit integer arithmetic (not on MSVC, which lacks it); fractions of doubles of every kind,
// far longer than the eight limbs kept in place, with values that Python's fractions computed
// (exact_rational_cases.h, written by scripts/gen_exact_rational_cases.py); and the algebraic laws
// hold on random ones. The bounds that linprog_certify rounds from the fractions bracket the exact
// cost; where its numerator and denominator fit a double they are within three units of the last
// place and exact where the cost is a double. Else they may be loose (0 for a tiny cost) or absent.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/global/linprog_certify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "exact_rational_cases.h"
#include "global/exact_rational.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using cora::ExactInt;
using cora::ExactRational;
using cora::Rng;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// The hexadecimal digits of the magnitude, "-" in front of a negative one.
std::string aux_hex(const ExactInt &x) {
    static const char *digits = "0123456789abcdef";
    std::string out;
    const auto &m = x.magnitude();
    for (std::size_t i = 0; i < m.size(); ++i) {
        for (int s = 0; s < 32; s += 4) {
            out.insert(out.begin(), digits[(m[i] >> s) & 0xfU]);
        }
    }
    const std::size_t first = out.find_first_not_of('0');
    out = first == std::string::npos ? "0" : out.substr(first);
    return x.negative() ? "-" + out : out;
}

std::string aux_hex(const Q &q) { return aux_hex(q.num()) + "/" + aux_hex(q.den()); }

/// The integer of the hexadecimal digits.
ExactInt aux_int(const std::string &text) {
    ExactInt x;
    for (const char c : text) {
        if (c != '-') {
            x = x.shl(4) + ExactInt(c <= '9' ? c - '0' : c - 'a' + 10);
        }
    }
    return text.front() == '-' ? -x : x;
}

/// Equal as doubles, two NaN included.
bool aux_same(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }


// Small fractions ---------------------------------------------------------------------------------

#if defined(__SIZEOF_INT128__)
using Wide = __int128;

/// The greatest common divisor of the magnitudes (Euclid).
Wide aux_gcd(Wide a, Wide b) {
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) {
        const Wide r = a % b;
        a = b;
        b = r;
    }
    return a;
}

/// Whether q is p / d in lowest terms with a positive denominator.
bool aux_is(const Q &q, Wide p, Wide d) {
    const Wide g = aux_gcd(p, d) * (d < 0 ? -1 : 1);
    p /= g;
    d /= g;
    return q.num() == ExactInt(static_cast<std::int64_t>(p)) &&
           q.den() == ExactInt(static_cast<std::int64_t>(d));
}

/// Arithmetic, order, floor and ceil of fractions of 30-bit integers against 128-bit integers.
void small_fractions() {
    Rng rng(5);
    const auto draw = [&](bool nonzero) {
        const auto v = static_cast<std::int64_t>(rng.uniform(-1073741824.0, 1073741824.0));
        return nonzero && v == 0 ? std::int64_t(1) : v;
    };
    bool ok = true;
    for (int k = 0; k < 2000; ++k) {
        const std::int64_t p = draw(false), q = draw(true), r = draw(k % 3 != 0), s = draw(true);
        const Q a{ExactInt(p), ExactInt(q)}, b{ExactInt(r), ExactInt(s)};
        ok = ok && aux_is(a, p, q) && aux_is(a + b, Wide(p) * s + Wide(r) * q, Wide(q) * s) &&
             aux_is(a - b, Wide(p) * s - Wide(r) * q, Wide(q) * s) &&
             aux_is(a * b, Wide(p) * r, Wide(q) * s);
        ok = ok && (r == 0 || aux_is(a / b, Wide(p) * s, Wide(q) * r));
        // the order: the sign of the difference over a positive denominator
        const Wide diff = (Wide(p) * s - Wide(r) * q) * ((q < 0) != (s < 0) ? -1 : 1);
        ok = ok && Q::compare(a, b) == (diff > 0 ? 1 : (diff < 0 ? -1 : 0));
        const Wide n = q < 0 ? -Wide(p) : Wide(p), d = q < 0 ? -Wide(q) : Wide(q);
        const Wide floor = n / d - (n % d < 0 ? 1 : 0), ceil = n / d + (n % d > 0 ? 1 : 0);
        ok = ok && a.floor() == ExactInt(static_cast<std::int64_t>(floor)) &&
             a.ceil() == ExactInt(static_cast<std::int64_t>(ceil));
    }
    check(ok, "small fractions: as in 128-bit integers");
}
#else
void small_fractions() {}
#endif


// The stored values -------------------------------------------------------------------------------

/// The arithmetic of long fractions against Python's.
void arithmetic_cases() {
    int bad = 0;
    std::size_t longest = 0;
    for (const cases::Arithmetic &c : cases::kArithmetic) {
        const Q x = Q::from_double(c.in[0]), y = Q::from_double(c.in[1]),
                z = Q::from_double(c.in[2]), w = Q::from_double(c.in[3]);
        const Q a = x * y + z, b = z * w - x;
        const Q chain = (a * b + a / b) * (a - b) / (b * b + Q(1));
        const Q values[] = {a, b, a + b, a - b, a * b, a / b, chain};
        for (std::size_t i = 0; i < 7; ++i) {
            bad += aux_hex(values[i]) == c.q[i] ? 0 : 1;
        }
        // the integers: floor, ceil, the shifts and the gcd
        const ExactInt ints[] = {a.floor(), a.ceil(), a.num().shl(c.k), a.num().shr(c.k),
                                 ExactInt::gcd(a.num(), b.num())};
        for (std::size_t i = 0; i < 5; ++i) {
            bad += aux_hex(ints[i]) == c.n[i] ? 0 : 1;
        }
        bad += Q::compare(a, b) == c.order ? 0 : 1;
        bad += aux_same(a.rat_up(), c.rat_up) ? 0 : 1;
        bad += aux_same((a.num().negative() ? -1.0 : 1.0) * a.num().nearest_bits(),
                        (a.num().negative() ? -1.0 : 1.0) * c.bits)
                   ? 0
                   : 1;
        longest = std::max(longest, chain.num().magnitude().size());
    }
    check(bad == 0,
          "fractions of doubles: " + std::to_string(bad) + " values differ from Python's");
    check(longest > 64, "the chains are far longer than the limbs kept in place");
}

/// The long division against Python's, the add-back step included.
void division_cases() {
    bool ok = true;
    for (const cases::Division &c : cases::kDivision) {
        ExactInt q, r;
        aux_int(c.u).divmod(aux_int(c.v), q, r);
        ok = ok && aux_hex(q) == c.q && aux_hex(r) == c.r;
    }
    check(ok, "the quotients and remainders as Python's");
}


// Limbs -------------------------------------------------------------------------------------------

/// Carries and borrows across the eight limbs kept in place: (2^k - 1) + 1 = 2^k and back.
void limb_boundary() {
    bool ok = true;
    for (std::int64_t k = 200; k < 340; ++k) {
        const ExactInt p = ExactInt::pow2(k), m = p - ExactInt(1);
        ok = ok && m + ExactInt(1) == p && p - m == ExactInt(1) && m.bit_length() == k &&
             p.shr(k) == ExactInt(1) && ExactInt(1).shl(k) == p && (-m) - ExactInt(1) == -p &&
             ExactInt::gcd(p, m).is_one() && (m * p).divided_by(p) == m;
    }
    check(ok, "carries and borrows across eight limbs");
}


// Laws --------------------------------------------------------------------------------------------

/// A random double over the whole range of exponents.
double aux_double(Rng &rng) {
    const double m = rng.uniform(-1.0, 1.0);
    return std::ldexp(m, static_cast<int>(rng.uniform(-1070.0, 1020.0)));
}

/// Commutative, associative, distributive, inverses and the order under sums.
void laws() {
    Rng rng(9);
    bool ok = true;
    for (int k = 0; k < 100; ++k) {
        const Q a = Q::from_double(aux_double(rng)) / Q::from_double(1.0 + aux_double(rng)),
                b = Q::from_double(aux_double(rng)) * Q::from_double(aux_double(rng)),
                c = Q::from_double(aux_double(rng)) + Q::from_double(0.1);
        ok = ok && a + b == b + a && a * b == b * a && (a + b) + c == a + (b + c) &&
             (a * b) * c == a * (b * c) && a * (b + c) == a * b + a * c;
        const Q &same = a;
        ok = ok && (a - same).is_zero() && a + Q(0) == a && a * Q(1) == a && -(-a) == a;
        ok = ok && (b.is_zero() || (a / b) * b == a);
        ok = ok && (Q::compare(a, b) == Q::compare(a + c, b + c)) &&
             (Q::compare(a, b) == -Q::compare(b, a));
        // lowest terms, a positive denominator
        ok = ok && a.den().sign() == 1 && ExactInt::gcd(a.num(), a.den()).is_one();
    }
    check(ok, "the laws of a field and of its order");
}


// Rounded bounds ----------------------------------------------------------------------------------

/// The number of doubles from a up to b (a <= b, both finite), at most 9.
int aux_ulps(double a, double b) {
    int k = 0;
    while (a < b && k < 9) {
        a = std::nextafter(a, std::numeric_limits<double>::infinity());
        ++k;
    }
    return k;
}

/// The bounds of a program whose variables are fixed: the exact cost rounded down and up.
void rounded_bounds() {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    int bad = 0, proved = 0, worst = 0;
    for (const cases::Bound &c : cases::kBounds) {
        cora::LinProg lp;
        lp.n = c.n;
        lp.lb.assign(c.point, c.point + c.n);
        lp.ub = lp.lb;
        const std::vector<double> cost(c.cost, c.cost + c.n);
        const cora::LinProgCertificate q = cora::linprog_certify(lp, {cost}).front();
        // a bound that is proved is a number on the right side, an infinite one only its own side
        if (q.lower) {
            bad += *q.lower <= c.down ? 0 : 1;
            ++proved;
            if (c.near && std::isfinite(*q.lower)) {
                worst = std::max(worst, aux_ulps(*q.lower, c.down));
                bad += c.down != c.up || *q.lower == c.down ? 0 : 1;
            }
        }
        if (q.upper) {
            bad += c.up <= *q.upper ? 0 : 1;
            ++proved;
            if (c.near && std::isfinite(*q.upper)) {
                worst = std::max(worst, aux_ulps(c.up, *q.upper));
                bad += c.down != c.up || *q.upper == c.up ? 0 : 1;
            }
        }
        bad += q.lower && *q.lower == kInf ? 1 : 0;
        bad += q.upper && *q.upper == -kInf ? 1 : 0;
    }
    check(bad == 0, "the rounded bounds bracket the cost: " + std::to_string(bad) + " do not");
    check(proved > 60, "most bounds are proved: " + std::to_string(proved));
    check(worst <= 3, "within three units of the last place: " + std::to_string(worst));
    std::printf("worst distance in units of the last place: %d\n", worst);
}

/// Costs whose numerator and denominator overflow a double: no NaN and no infinity of the wrong
/// side comes out as a bound.
void overflowing_bounds() {
    cora::LinProg lp;
    lp.n = 2;
    lp.lb = {1.0, std::numeric_limits<double>::denorm_min()};
    lp.ub = lp.lb;
    const auto q = cora::linprog_certify(lp, {{1.0, 1.0}, {-1.0, -1.0}});
    check(q[0].lower == 1.0 && q[0].upper == std::nextafter(1.0, 2.0), "1 + 2^-1074");
    check(q[1].lower == -std::nextafter(1.0, 2.0) && q[1].upper == -1.0, "-(1 + 2^-1074)");
    cora::LinProg big;
    big.n = 1;
    big.lb = {0x1p600};
    big.ub = big.lb;
    const auto r = cora::linprog_certify(big, {{0x1p600}, {-0x1p600}});
    check(!r[0].lower && !r[1].upper, "2^1200 has no finite lower, -2^1200 no finite upper bound");
}

/// A double of any magnitude and sign, among them 0, subnormals and the largest.
double aux_any_double(Rng &rng) {
    const double kind = rng.uniform(0.0, 1.0);
    if (kind < 0.08) {
        return 0.0;
    }
    const double m = 2.0 * rng.uniform(0.0, 1.0) - 1.0;
    if (kind < 0.16) {
        return m * std::numeric_limits<double>::max();
    }
    if (kind < 0.24) {
        return std::ldexp(m, -1060);
    }
    return std::ldexp(m, kind < 0.6 ? int(60 * m) : int(2000 * (rng.uniform(0.0, 1.0) - 0.5)));
}

/// ExactSum of doubles and of products against the fractions: the sign and the value of a sum,
/// and of sums scaled and added up, cancellation included.
void exact_sums() {
    Rng rng(11);
    int bad = 0;
    cora::ExactSum sum, total;
    for (int run = 0; run < 3000; ++run) {
        Q exact_total;
        total.clear();
        for (int part = 0; part < 4; ++part) {
            Q exact;
            sum.clear();
            const int terms = 1 + int(12 * rng.uniform(0.0, 1.0));
            for (int k = 0; k < terms; ++k) {
                const double a = aux_any_double(rng), b = aux_any_double(rng);
                if (rng.uniform(0.0, 1.0) < 0.5) {
                    sum.add(a);
                    exact = exact + Q::from_double(a);
                } else {
                    sum.add_product(a, b);
                    exact = exact + Q::from_double(a) * Q::from_double(b);
                }
                // the same term taken back, to cancel
                if (rng.uniform(0.0, 1.0) < 0.2) {
                    sum.add(-a);
                    exact = exact - Q::from_double(a);
                }
            }
            bad += sum.sign() == exact.sign() && sum.value() == exact ? 0 : 1;
            const double s = aux_any_double(rng);
            total.add_scaled(sum, s);
            exact_total = exact_total + exact * Q::from_double(s);
        }
        bad += total.value() == exact_total ? 0 : 1;
    }
    check(bad == 0, "ExactSum is the fraction: " + std::to_string(bad) + " are not");
}

/// The magnitude in a double, bit by bit: v = 2 v + bit, rounded each step.
double aux_bit_by_bit(const ExactInt &x) {
    double v = 0.0;
    for (std::int64_t i = x.bit_length() - 1; i >= 0; --i) {
        v = v + v;
        if (x.bit(i)) {
            v = v + 1.0;
        }
    }
    return v;
}

/// nearest_bits, taken at once, is the bit by bit value: all lengths, ties and overflow.
void bits_in_a_double() {
    Rng rng(13);
    int bad = 0;
    for (int run = 0; run < 4000; ++run) {
        const int length = 1 + int((run % 40 == 0 ? 1100 : 140) * rng.uniform(0.0, 1.0));
        // runs of ones and zeros, so that ties and carries occur
        const double ones = run % 3 == 0 ? 0.95 : (run % 3 == 1 ? 0.05 : 0.5);
        ExactInt x(1);
        for (int i = 1; i < length; ++i) {
            x = x.shl(1) + ExactInt(rng.uniform(0.0, 1.0) < ones ? 1 : 0);
        }
        bad += x.nearest_bits() == aux_bit_by_bit(x) ? 0 : 1;
    }
    check(bad == 0, "nearest_bits is bit by bit: " + std::to_string(bad) + " are not");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const cora::LinProgCheckScope on("on");
    small_fractions();
    arithmetic_cases();
    division_cases();
    laws();
    limb_boundary();
    rounded_bounds();
    overflowing_bounds();
    exact_sums();
    bits_in_a_double();
    return test::finish("exact rational property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
