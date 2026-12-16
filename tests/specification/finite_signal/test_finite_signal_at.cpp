// test_finite_signal_at - the value of a finite signal at a time

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/at.m
// PROPERTY: specification/signals/@finiteSignal/at.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const bool tt = true, ff = false;

/// CORA's cases; on random signals the value of the cell [time[i-1], time[i]) containing t.
void run(const std::string &b) {
    const FB s1({1.2, 2.3, 3.0}, {tt, ff, tt}), s2({2.7}, {ff});
    check(s1.at(0) && s1.at(1) && !s1.at(1.2) && !s1.at(2.2) && s1.at(2.3) && s1.at(3.0),
          b + ": sig1");
    check(!s2.at(0) && !s2.at(1.9) && !s2.at(2.7), b + ": sig2");
    Rng rng(41);
    for (int i = 0; i < 20; ++i) {
        const FK s = fin_test::random_signal<Kleene>(rng);
        for (const double t : fin_test::times(s.duration())) {
            std::size_t c = 0;
            while (c + 1 < s.time().size() && s.time()[c] <= t) {
                ++c;
            }
            check(s.at(t) == s.value()[c], b + ": the cell");
        }
    }
    // an invalid input is refused
    check(test::raises([&s1] { s1.at(3.5); }, Error::wrong_value), b + ": beyond the duration");
    check(test::raises([&s1] { s1.at(-0.5); }, Error::wrong_value), b + ": negative");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s1.at(0), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_at");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
