// test_finite_signal_find_intervals - the intervals of the cells that satisfy a condition

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/findIntervals.m
// PROPERTY: specification/signals/@finiteSignal/findIntervals.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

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

/// CORA's cases; on random signals the runs of cells cover exactly the times of the condition.
void run(const std::string &b) {
    const FK s1({1.2, 2.4, 2.7, 3.9, 4.0, 4.5, 6.7}, {kt, ku, kf, ku, kf, kt, ku});
    const FK s2({0.9, 1.3, 3.0, 3.9, 4.2, 6.3}, {ku, kf, kt, ku, kt, ku});
    const auto pos = [](Kleene v) { return v > Kleene::false_; };
    const auto tru = [](Kleene v) { return v == Kleene::true_; };
    // CORA's cases on two Kleene signals
    check(s1.find_intervals(pos) == std::vector<StlInterval>{StlInterval(0, 2.4),
                                                             StlInterval(2.7, 3.9),
                                                             StlInterval(4.0, 6.7)},
          b + ": 1");
    check(s1.find_intervals(tru) ==
              std::vector<StlInterval>{StlInterval(0, 1.2), StlInterval(4.0, 4.5)},
          b + ": 2");
    check(s1.find_intervals([](Kleene) { return true; }) ==
              std::vector<StlInterval>{StlInterval(0, 6.7)},
          b + ": 3");
    check(s1.find_intervals([](Kleene) { return false; }).empty(), b + ": 4");
    // the second signal
    check(s2.find_intervals(pos) ==
              std::vector<StlInterval>{StlInterval(0, 0.9), StlInterval(1.3, 6.3)},
          b + ": 5");
    Rng rng(44);
    for (int i = 0; i < 20; ++i) {
        const FK s = fin_test::random_signal<Kleene>(rng);
        const std::vector<StlInterval> found = s.find_intervals(pos);
        for (const double t : fin_test::times(s.duration())) {
            bool in = false;
            for (const StlInterval &I : found) {
                in = in || (I.lower() <= t && t < I.upper()) ||
                     (t == I.upper() && t == s.duration());
            }
            check(in == pos(s.at(t)), b + ": cover");
        }
    }
    // an invalid input is refused
    check(test::raises([&s1] { s1.find_intervals(nullptr); }, Error::wrong_value),
          b + ": no condition");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s1.find_intervals(tru).size() == 2, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_find_intervals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
