// test_lean_exact_time - ExactTime against CORALean's exact time, bit for bit
//
// ExactTime keeps a sum of doubles as an integer count of 2^-1074; CORALean keeps it as a
// rational. The sums, differences and multiples of random doubles (any exponent from 2^-70 to
// 2^5, with the cancellations of a sum that runs back to zero), the comparisons of two sums, and
// the two roundings of the adaptive algorithms are the same: the text of every time, `nearest` (to
// nearest, ties to even: a sum on the tie of 1 + 2^-53, just above it, and 1 + 3 * 2^-53) and
// `rat_up` (the numerator built bit by bit, then divided; 0 for a negative time). The terms stay
// above 2^-1000: below it the denominator of `rat_up` is no double, and CORALean's `ratUp` differs
// there.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/exact_time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/exact_time.h"
#include "global/exact_time.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum of the doubles as an ExactTime.
ExactTime aux_sum(const std::vector<double> &terms) {
    ExactTime t;
    for (const double x : terms) {
        t = t + x;
    }
    return t;
}

/// n doubles of the exponents from 2^-70 to 2^5, of both signs.
std::vector<double> aux_terms(Random &rnd, std::size_t n) {
    std::vector<double> terms;
    terms.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        terms.push_back(std::ldexp(rnd.scalar(), int(rnd.uniform(-70, 5))));
    }
    return terms;
}

/// ExactTime and the oracle agree on the sums a and b and the multiplier k.
void aux_agree(const std::vector<double> &a, const std::vector<double> &b, std::uint32_t k) {
    const lean::ExactTimeAnswer theirs = lean::exact_time(a, b, k);
    const ExactTime x = aux_sum(a), y = aux_sum(b);
    test::check(x.text() == theirs.sum, "exact_time: the text of the sum");
    test::check((x - y).text() == theirs.diff, "exact_time: the text of the difference");
    test::check(x.times(k).text() == theirs.times, "exact_time: the text of the multiple");
    check(x < y, theirs.lt);
    check(x <= y, theirs.le);
    check(x.nearest(), theirs.nearest);
    check((x - y).nearest(), theirs.diff_nearest);
    check(x.rat_up(), theirs.rat_up);
    check((x - y).rat_up(), theirs.diff_rat_up);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("global.exactTime", [](Random &rnd) {
        // 1. random sums, differences and multiples
        for (std::size_t n = 1; n <= 12; ++n) {
            aux_agree(aux_terms(rnd, n), aux_terms(rnd, n % 4), std::uint32_t(3 * n + 1));
        }
        // 2. a sum that cancels back: the times of a run, then taken away again
        {
            std::vector<double> run = aux_terms(rnd, 6);
            std::vector<double> all = run;
            for (const double x : run) {
                all.push_back(-x);
            }
            aux_agree(all, run, 7);
            aux_agree(run, all, 0);
        }
        // 3. the steps of an adaptive run: the time left after n steps of 0.1
        {
            std::vector<double> steps(37, 0.1);
            aux_agree(steps, {3.7}, 100);
            aux_agree({3.7}, steps, 1000000);
        }
        // 4. the ties of the rounding to nearest, and the sums just beside them
        const double eps = std::ldexp(1.0, -53);
        aux_agree({1.0, eps}, {}, 1);
        aux_agree({1.0, eps, std::ldexp(1.0, -100)}, {}, 1);
        aux_agree({1.0, 3 * eps}, {}, 1);
        aux_agree({1.0, 3 * eps, -std::ldexp(1.0, -100)}, {}, 1);
        aux_agree({-1.0, -eps}, {}, 1);
        aux_agree({std::ldexp(1.0, 60), 1.0, 0.5}, {}, 1);
        // 5. zero, and a negative time (rat_up is zero)
        aux_agree({}, {}, 5);
        aux_agree({0.0}, {1.0}, 2);
        aux_agree({-0.25}, {}, 3);
        // 6. subnormal numbers, whose mantissa is shorter than 53 bits
        aux_agree({0x1p-1074, 0x1.8p-1060, -0x1p-1030}, {0x1.234p-1040}, 3);
    });
    return test::finish("lean exact_time");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
