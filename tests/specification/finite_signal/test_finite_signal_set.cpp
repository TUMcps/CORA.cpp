// test_finite_signal_set - a finite signal with a value on a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@finiteSignal/set.m
// PROPERTY: specification/signals/@finiteSignal/set.m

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
const bool tt = true, ff = false;
const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;

/// CORA's cases; on random signals the value on [lb, ub), the signal's own elsewhere.
void run(const std::string &b) {
    const FB bs({1.2, 2.3, 3.0}, {tt, ff, tt});
    const FK ks({1.2, 2.3, 3.0}, {ku, kf, kt});
    // CORA's cases on a Boolean and a Kleene signal
    check(fin_test::is(bs.set(StlInterval(1, 2), tt), {2.0, 2.3, 3.0}, {tt, ff, tt}), b + ": 1");
    check(fin_test::is(bs.set(StlInterval(1, 2), ff), {1.0, 2.3, 3.0}, {tt, ff, tt}), b + ": 2");
    check(fin_test::is(bs.set(StlInterval(1, 3), ff), {1.0, 3.0}, {tt, ff}), b + ": 3");
    check(fin_test::is(bs.set(StlInterval(1, 3), tt), {3.0}, {tt}), b + ": 4");
    check(fin_test::is(bs.set(StlInterval(0, 1.5), ff), {2.3, 3.0}, {ff, tt}), b + ": 5");
    // intervals that start at a cell end
    check(fin_test::is(bs.set(StlInterval(1.2, 2.3), tt), {3.0}, {tt}), b + ": 6");
    check(fin_test::is(bs.set(StlInterval(1.2, 2.3), ff), {1.2, 2.3, 3.0}, {tt, ff, tt}),
          b + ": 7");
    check(fin_test::is(bs.set(StlInterval(1.2, 1.8), tt), {1.8, 2.3, 3.0}, {tt, ff, tt}),
          b + ": 8");
    check(fin_test::is(ks.set(StlInterval(1.2, 1.8), kt), {1.2, 1.8, 2.3, 3.0}, {ku, kt, kf, kt}),
          b + ": 9");
    // a first cell of length 0, whose value equals the one set
    check(fin_test::is(FB({0.0, 2.0}, {tt, ff}).set(StlInterval(0, 1), tt), {1.0, 2.0}, {tt, ff}),
          b + ": first cell of length 0");
    Rng rng(47);
    for (int i = 0; i < 40; ++i) {
        const FK s = fin_test::random_signal<Kleene>(rng);
        const std::vector<double> u = rng.uniform(3, 0.0, 1.0);
        const double lo = std::floor(u[0] * 20) / 4, hi = lo + 0.25 * (1 + std::floor(u[1] * 12));
        if (std::max(lo, 0.0) >= std::min(hi, s.duration())) {
            continue;
        }
        const Kleene v = fin_test::all_values<Kleene>()[static_cast<std::size_t>(u[2] * 3)];
        const FK r = s.set(StlInterval(lo, hi), v);
        for (const double t : fin_test::times(s.duration())) {
            const bool in = (lo <= t && t < hi) || (t == s.duration() && hi >= t);
            check(r.at(t) == (in ? v : s.at(t)), b + ": pointwise");
        }
    }
    // an invalid input is refused
    check(test::raises([&bs] { bs.set(StlInterval(4, 5), tt); }, Error::wrong_value),
          b + ": no time left");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(bs.set(StlInterval(1, 3), tt).duration() == 3.0, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
