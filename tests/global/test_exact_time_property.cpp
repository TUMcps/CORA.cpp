// test_exact_time_property - the exact sum of doubles against integer arithmetic
//
// Seeded random doubles that are integer multiples of 2^-60 below 2^40 are also integers of a
// 128-bit type, where the sum is exact. The ExactTime of any order of the sums, its differences,
// its multiples and its comparisons are those of the integers; nearest() is the integer rounded to
// the nearest double, and rat_up() is that double within two units of the last place (it is exact
// for a numerator of at most 53 bits).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/exact_time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/exact_time.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::ExactTime;
using cora::Rng;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

// the reference is 128-bit integer arithmetic, which MSVC lacks: there the test checks nothing
#if defined(__SIZEOF_INT128__)
namespace {

using Wide = __int128;

/// The integer count of 2^-60 that a double of the draw is, and the double itself.
struct Draw {
    Wide units;
    double value;
};

Draw random_draw(Rng &rng) {
    // a 40-bit integer times 2^k with k in [-60, -20]: a multiple of 2^-60 below 2^20
    const auto mantissa =
        static_cast<std::int64_t>(rng.uniform(0.0, 1.0) * 1099511627775.0) - 549755813887;
    const int k = -60 + static_cast<int>(rng.uniform(0.0, 40.999));
    return {static_cast<Wide>(mantissa) << (k + 60), std::ldexp(static_cast<double>(mantissa), k)};
}

/// The double nearest to units * 2^-60.
double rounded(Wide units) { return std::ldexp(static_cast<double>(units), -60); }

/// The sums in any order, and the differences, multiples and comparisons.
void arithmetic(Rng &rng) {
    for (int rep = 0; rep < 40; ++rep) {
        std::vector<Draw> d;
        d.reserve(12);
        for (int i = 0; i < 12; ++i) {
            d.push_back(random_draw(rng));
        }
        ExactTime forward, backward;
        Wide total = 0;
        for (size_t i = 0; i < d.size(); ++i) {
            forward = forward + d[i].value;
            backward = backward + d[d.size() - 1 - i].value;
            total += d[i].units;
        }
        check(forward.text() == backward.text(), "the sum does not depend on the order");
        check(forward.nearest() == rounded(total), "nearest is the exact sum rounded to nearest");
        // (a + b) - b is a, and the comparisons are those of the integers
        const ExactTime a(d[0].value), b(d[1].value);
        check(((a + d[1].value) - b).text() == a.text(), "(a + b) - b is a");
        check((a < b) == (d[0].units < d[1].units) && (a <= b) == (d[0].units <= d[1].units),
              "comparisons");
        // k times the time is k times the integer
        const auto k = static_cast<std::uint32_t>(rng.uniform(0.0, 1.0) * 4000000000.0);
        check(a.times(k).nearest() == rounded(d[0].units * static_cast<Wide>(k)),
              "times k is exact");
        // the time left t_final - t, as the adaptive algorithms compare it with a step size
        const Wide left = d[0].units - d[1].units;
        check(((a - b) < ExactTime(d[2].value)) == (left < d[2].units),
              "the time left against a step size");
        check((a - b).nearest() == rounded(left), "the time left, rounded");
        // rat_up is the time left as a double, within two units of the last place; 0 below 0
        const double up = (a - b).rat_up();
        if (left <= 0) {
            check(up == 0.0, "rat_up of a negative time is 0");
        } else {
            const double near = rounded(left);
            check(std::abs(up - near) <= 2.0 * std::nextafter(near, 1e300) - 2.0 * near,
                  "rat_up is within two ulp of nearest");
        }
    }
}

/// A time of at most 53 significant bits is a double: nearest and rat_up give it back.
void doubles_come_back(Rng &rng) {
    for (int rep = 0; rep < 100; ++rep) {
        const double x = rng.uniform(-1e3, 1e3) * std::ldexp(1.0, int(rng.uniform(-40.0, 40.0)));
        const ExactTime t(x);
        check(t.nearest() == x, "a double is its own nearest");
        if (x > 0) {
            check(t.rat_up() == x, "a double is its own rat_up");
        }
        check((t + (-x)).nearest() == 0.0 && (t + (-x)).text() == ExactTime().text(), "x - x is 0");
    }
    // the subnormals and the largest doubles are held
    const double tiny = std::ldexp(1.0, -1074), huge = std::ldexp(1.0, 1000);
    check((ExactTime(tiny) + tiny).nearest() == 2 * tiny, "the least doubles add");
    check((ExactTime(huge) + huge - ExactTime(huge)).nearest() == huge,
          "large doubles add and cancel");
    check((ExactTime(1.0) + std::ldexp(1.0, -100) - ExactTime(1.0)).nearest() ==
              std::ldexp(1.0, -100),
          "1 + 2^-100 - 1 is 2^-100");
}

} // namespace
#endif


// ===========================================  MAIN  =========================================== //

int main() {
#if defined(__SIZEOF_INT128__)
    Rng rng(32);
    arithmetic(rng);
    doubles_come_back(rng);
#endif
    return test::finish("exact_time property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
