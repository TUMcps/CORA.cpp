// test_finite_signal_until - the until of two finite signals over a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/until.m
// PROPERTY: specification/signals/@finiteSignal/until.m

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
const Kleene kf = Kleene::false_;

/// CORA's cases with Boolean signals, and Kleene signals between the untils of their refinements.
void run(const std::string &b) {
    const FB p({1, 3, 4, 14, 16}, {ff, tt, ff, tt, ff}), q({4, 6, 12, 16}, {ff, tt, ff, tt});
    check(fin_test::is(p.until(StlInterval(2, 4), q), {8.0, 12.0, 16.0}, {ff, tt, ff}),
          b + ": 1.1");
    check(fin_test::is(p.until(StlInterval(1, 2), q), {4.0, 5.0, 10.0, 13.0, 16.0},
                       {ff, tt, ff, tt, ff}),
          b + ": 1.2");
    // CORA's second pair of signals
    const FB p2({2, 11, 14}, {ff, tt, ff}), q2({8, 10, 14}, {ff, tt, ff});
    check(fin_test::is(p2.until(StlInterval(0, 1), q2), {7.0, 10.0, 14.0}, {ff, tt, ff}),
          b + ": 2.1");
    check(fin_test::is(p2.until(StlInterval(0), q2), {8.0, 10.0, 14.0}, {ff, tt, ff}), b + ": 2.2");
    check(fin_test::is(p2.until(StlInterval(1, 2), q2), {6.0, 9.0, 14.0}, {ff, tt, ff}),
          b + ": 2.3");
    check(fin_test::is(p2.until(StlInterval(8, 9), q2), {14.0}, {ff}), b + ": 2.4");
    check(fin_test::is(p2.until(StlInterval(1, 9), q2), {2.0, 9.0, 14.0}, {ff, tt, ff}),
          b + ": 2.5");
    check(fin_test::is(p2.until(StlInterval(6, 7), q2), {2.0, 4.0, 14.0}, {ff, tt, ff}),
          b + ": 2.6");
    check(fin_test::is(p2.until(StlInterval(0, 4), q2), {4.0, 10.0, 14.0}, {ff, tt, ff}),
          b + ": 2.7");
    check(fin_test::is(p2.until(StlInterval(1, 4), q2), {4.0, 9.0, 14.0}, {ff, tt, ff}),
          b + ": 2.8");
    check(fin_test::is(p2.until(StlInterval(0, 5), q2), {3.0, 10.0, 14.0}, {ff, tt, ff}),
          b + ": 2.9");
    // CORA's third pair
    const FB q3({1, 4, 8, 10, 14}, {ff, tt, ff, tt, ff});
    // a delay 0 makes q3 its own witness, also where p2 is false ([1, 2))
    check(fin_test::is(p2.until(StlInterval(0, 1), q3), {1.0, 4.0, 7.0, 10.0, 14.0},
                       {ff, tt, ff, tt, ff}),
          b + ": 3.1");
    check(fin_test::is(p2.until(StlInterval(0), q3), {1.0, 4.0, 8.0, 10.0, 14.0},
                       {ff, tt, ff, tt, ff}),
          b + ": 3.2");
    check(fin_test::is(p2.until(StlInterval(1, 2), q3), {2.0, 3.0, 6.0, 9.0, 14.0},
                       {ff, tt, ff, tt, ff}),
          b + ": 3.3");
    // random Kleene signals: the runs of values at least up, by the definition
    Rng rng(48);
    const auto at_least = [](Kleene up) { return [up](Kleene v) { return v >= up; }; };
    for (int i = 0; i < 30; ++i) {
        const FK l = fin_test::random_signal<Kleene>(rng, 6),
                 r = fin_test::random_signal<Kleene>(rng, 6);
        const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
        const double lo = std::floor(u[0] * 6) / 2, hi = lo + std::floor(u[1] * 4) / 2;
        for (const Kleene up : {Kleene::unknown, Kleene::true_}) {
            const FK k = l.until(StlInterval(lo, hi), r, kf, up);
            const std::vector<StlInterval> L = l.find_intervals(at_least(up)),
                                           R = r.find_intervals(at_least(up));
            // inside the pieces (odd sixteenths): a witness t' on the sixteenths, closed runs
            for (double t = 1.0 / 16; t < 6; t += 1.0 / 8) {
                bool ref = false;
                for (double tp = t + lo; tp <= std::min(t + hi, 6.0); tp += 1.0 / 16) {
                    for (const StlInterval &A : L) {
                        for (const StlInterval &C : R) {
                            ref = ref || (A.lower() <= t && tp <= A.upper() && C.lower() <= tp &&
                                          tp <= C.upper());
                        }
                    }
                }
                for (const StlInterval &C : R) {
                    ref = ref || (lo == 0 && C.lower() <= t && t <= C.upper());
                }
                check(k.at(t) == (ref ? up : kf), b + ": by the definition");
            }
        }
    }
    // an invalid input is refused
    check(test::raises([&p, &q2] { p.until(StlInterval(0, 1), q2); }, Error::wrong_value),
          b + ": durations differ");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(p.until(StlInterval(2, 4), q).duration() == 16, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_until");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
