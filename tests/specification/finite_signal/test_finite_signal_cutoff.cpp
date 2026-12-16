// test_finite_signal_cutoff - a finite signal cut at a duration

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/cutoff.m
// PROPERTY: specification/signals/@finiteSignal/cutoff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const bool tt = true, ff = false;

/// CORA's cases; on random signals the values up to the new duration are kept.
void run(const std::string &b) {
    const FB s1({1.2, 2.3, 3.0}, {tt, ff, tt}), s2({2.7}, {ff});
    check(fin_test::is(s1.cutoff(2.7), {1.2, 2.3, 2.7}, {tt, ff, tt}) &&
              fin_test::is(s1.cutoff(3.0), {1.2, 2.3, 3.0}, {tt, ff, tt}),
          b + ": 1, 2");
    check(fin_test::is(s1.cutoff(2.0), {1.2, 2.0}, {tt, ff}) &&
              fin_test::is(s1.cutoff(2.3), {1.2, 2.3}, {tt, ff}),
          b + ": 3, 4");
    check(fin_test::is(s1.cutoff(0.1), {0.1}, {tt}) && fin_test::is(s1.cutoff(0), {0.0}, {tt}),
          b + ": 5, 6");
    check(fin_test::is(s2.cutoff(2.7), {2.7}, {ff}) && fin_test::is(s2.cutoff(1.2), {1.2}, {ff}),
          b + ": 7, 8");
    Rng rng(43);
    for (int i = 0; i < 20; ++i) {
        const FK s = fin_test::random_signal<Kleene>(rng);
        const double d = std::floor(rng.uniform(0.0, 1.0) * s.duration() * 4) / 4;
        const FK c = s.cutoff(d);
        for (const double t : fin_test::times(d)) {
            check(t == d || c.at(t) == s.at(t), b + ": pointwise");
        }
    }
    // an invalid input is refused
    check(test::raises([&s1] { s1.cutoff(4); }, Error::wrong_value), b + ": beyond the duration");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s1.cutoff(2.0).duration() == 2.0, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_cutoff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
