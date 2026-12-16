// test_finite_signal_indicator - the finite signal of a value on a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/indicator.m
// PROPERTY: specification/signals/@finiteSignal/indicator.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const bool ff = false;
const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;

/// CORA's cases; on random intervals val on [lower, upper) and false elsewhere.
void run(const std::string &b) {
    // CORA's cases inside, at and beyond the ends
    check(
        fin_test::is(FK::indicator(3.0, StlInterval(2.3, 2.7), kt), {2.3, 2.7, 3.0}, {kf, kt, kf}),
        b + ": 1");
    check(
        fin_test::is(FK::indicator(3.0, StlInterval(2.3, 2.7), ku), {2.3, 2.7, 3.0}, {kf, ku, kf}),
        b + ": 2");
    check(fin_test::is(FK::indicator(3.0, StlInterval(2.3, 2.7), kf), {3.0}, {kf}), b + ": 3");
    check(fin_test::is(FK::indicator(3.0, StlInterval(0.0, 2.7), kt), {2.7, 3.0}, {kt, kf}),
          b + ": 4");
    check(fin_test::is(FK::indicator(3.0, StlInterval(2.3, 3.0), kt), {2.3, 3.0}, {kf, kt}),
          b + ": 5");
    check(fin_test::is(FK::indicator(3.0, StlInterval(0.0, 3.0), kt), {3.0}, {kt}), b + ": 6");
    // intervals that reach beyond the duration
    check(fin_test::is(FK::indicator(3.0, StlInterval(2.7, 4.3), kt), {2.7, 3.0}, {kf, kt}),
          b + ": 7");
    check(fin_test::is(FK::indicator(3.0, StlInterval(0, 4.3), kt), {3.0}, {kt}), b + ": 8");
    check(fin_test::is(FB::indicator(3.0, StlInterval(4.2, 5.7)), {3.0}, {ff}), b + ": 10");
    Rng rng(45);
    for (int i = 0; i < 20; ++i) {
        const std::vector<double> u = rng.uniform(3, 0.0, 1.0);
        const double lo = std::floor(u[0] * 16) / 4, hi = lo + 0.25 * (1 + std::floor(u[1] * 12)),
                     dur = 0.5 + std::floor(u[2] * 8) / 2;
        const FK s = FK::indicator(dur, StlInterval(lo, hi), ku);
        for (const double t : fin_test::times(dur)) {
            const bool in = lo < dur && ((lo <= t && t < hi) || (t == dur && hi >= dur));
            check(s.at(t) == (in ? ku : kf), b + ": pointwise");
        }
    }
    // an invalid input is refused
    check(test::raises([] { FB::indicator(3.0, StlInterval(1)); }, Error::wrong_value),
          b + ": a point");
    check(test::raises([] { FB::indicator(-1.0, StlInterval(1, 2)); }, Error::wrong_value),
          b + ": a negative duration");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(FB::indicator(3.0, StlInterval(1, 2)).at(1.5), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_indicator");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
