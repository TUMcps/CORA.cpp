// test_finite_signal_max - the largest value of a finite signal on a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/max.m
// PROPERTY: specification/signals/@finiteSignal/max.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;

/// CORA's cases; on random intervals the largest value of the closed cells that meet the interval.
void run(const std::string &b) {
    const FK s1({1.2, 2.4, 2.7, 3.9, 4.0, 4.5, 6.7}, {kt, ku, kf, ku, kf, kt, ku}), s2({3.2}, {ku});
    const auto m = [](const FK &s, double lo, double hi) { return s.max(StlInterval(lo, hi)); };
    check(m(s1, 1.0, 2.0) == kt && m(s1, 2.0, 2.2) == ku && m(s1, 2.0, 3.0) == ku &&
              m(s1, 2.4, 2.6) == ku,
          b + ": 1-4");
    check(m(s1, 2.5, 2.7) == ku && m(s1, 2.5, 2.6) == kf && m(s1, 1.0, 5.0) == kt &&
              m(s1, 5.0, 9.0) == ku,
          b + ": 5-8");
    check(m(s1, 1.2, 2.0) == kt && m(s1, 0.0, 6.7) == kt && m(s1, 0.0, 9.0) == kt, b + ": 9-11");
    // a signal of one cell
    check(m(s2, 1.2, 2.3) == ku && m(s2, 1.0, 1.0) == ku && m(s2, 0.0, 3.2) == ku &&
              m(s2, 0.0, 5.0) == ku,
          b + ": 12-15");
    check(m(s2, 5.0, 9.0) == kf, b + ": beyond");
    // random signals and intervals against the closed cells
    Rng rng(46);
    for (int i = 0; i < 20; ++i) {
        const FK s = fin_test::random_signal<Kleene>(rng);
        const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
        const double lo = std::floor(u[0] * 40) / 4, hi = lo + std::floor(u[1] * 8) / 4;
        Kleene ref = kf;
        double start = 0;
        for (std::size_t c = 0; c < s.time().size(); ++c) {
            if (start <= hi && lo <= s.time()[c]) {
                ref = std::max(ref, s.value()[c]);
            }
            start = s.time()[c];
        }
        check(s.max(StlInterval(lo, hi)) == ref, b + ": closed cells");
    }
    // an invalid input is refused
    check(test::raises([&s1] { s1.max(StlInterval()); }, Error::empty_set), b + ": empty");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(m(s1, 1.0, 2.0) == kt, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_max");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
