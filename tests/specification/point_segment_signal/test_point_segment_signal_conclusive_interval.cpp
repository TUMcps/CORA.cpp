// test_point_segment_signal_conclusive_interval - the conclusive interval from 0

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:conclusiveInterval
// PROPERTY: specification/signals/fourValuedSignal.m:conclusiveInterval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;

/// CORA's cases; on random signals every time of the result is conclusive or ignored.
void run(const std::string &b) {
    const FourValued T = FourValued::true_, U = FourValued::unknown, F = FourValued::false_,
                     I = FourValued::inconclusive;
    const auto ind = [=](const StlInterval &J, FourValued v) {
        return FourValuedSignal::indicator(J, v, I);
    };
    check(ind(StlInterval(0, 1), T).conclusive_interval(StlInterval()) == StlInterval(0, 1),
          b + ": 1");
    check(ind(StlInterval(0, 1), U).conclusive_interval(StlInterval()) == StlInterval(0, 1),
          b + ": 2");
    check(ind(StlInterval(0, 1), F).conclusive_interval(StlInterval()) == StlInterval(0, 1),
          b + ": 3");
    check(ind(StlInterval(0, 1), I).conclusive_interval(StlInterval()).is_empty_object(),
          b + ": 4");
    check(ind(StlInterval(0, 1, false), T).conclusive_interval(StlInterval()).is_empty_object(),
          b + ": 5");
    check(ind(StlInterval(0, 1, false), T).conclusive_interval(StlInterval(0)) ==
              StlInterval(0, 1, true, false),
          b + ": 6");
    // a signal false on [4, 5] and different ignored times
    const FourValuedSignal s = ind(StlInterval(0, 1), T).set(StlInterval(4, 5), F);
    check(s.conclusive_interval(StlInterval()) == StlInterval(0, 1), b + ": 7");
    check(s.conclusive_interval(StlInterval(1, 3)) == StlInterval(0, 3), b + ": 8");
    check(s.conclusive_interval(StlInterval(2, 3)) == StlInterval(0, 1), b + ": 9");
    check(s.conclusive_interval(StlInterval(1, 4, false)) == StlInterval(0, 5), b + ": 10");
    check(ind(StlInterval(0, 1, true, false), T)
                  .set(StlInterval(4, 5, false), F)
                  .conclusive_interval(StlInterval(1, 4, false)) == StlInterval(0, 1, true, false),
          b + ": 11");
    check(FourValuedSignal::uniform_signal(T).conclusive_interval(StlInterval()) ==
              StlInterval(0, sig_test::kInf),
          b + ": all");
    // random signals: conclusive or ignored on the result
    Rng rng(35);
    for (int i = 0; i < 30; ++i) {
        const FourValuedSignal r = sig_test::random_signal<FourValued>(rng);
        const StlInterval ignore = sig_test::random_interval(rng),
                          C = r.conclusive_interval(ignore);
        for (const double t : sig_test::times()) {
            check(!sig_test::member(C, t) || r.at(t) != I || sig_test::member(ignore, t),
                  b + ": conclusive");
        }
    }
    // an invalid input is refused (the operand)
    check(test::raises(
              [] { FourValuedSignal({0}, {FourValued::true_}).conclusive_interval(StlInterval()); },
              Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s.conclusive_interval(StlInterval()) == StlInterval(0, 1), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_conclusive_interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
