// test_tentative_kleene_signal_get_interval - the observations on an interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:getInterval
// PROPERTY: specification/signals/tentativeKleeneSignal.m:getInterval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
using TKS = TentativeKleeneSignal;
const FourValued tt = FourValued::true_, uu = FourValued::unknown, ff = FourValued::false_,
                 ii = FourValued::inconclusive;

/// CORA's signal: can be true on [1, 3), can be false on (2, 4].
TKS sample() {
    return {B::indicator(StlInterval(1, 3, true, false), true, false),
            B::indicator(StlInterval(2, 4, false, true), true, false)};
}

/// CORA's cases; on random intervals the observations there and inconclusive elsewhere.
void run(const std::string &b) {
    const TKS s = sample();
    const auto ind = [](const StlInterval &I, FourValued v) {
        return FourValuedSignal::indicator(I, v, ii);
    };
    const FourValuedSignal all =
        ind(StlInterval(1, 2), tt).set(StlInterval(2, 3, false), uu).set(StlInterval(3, 4), ff);
    check(s.get_interval(StlInterval(1, 4)) == all, b + ": 1");
    check(s.get_interval(StlInterval(1, 2)) == ind(StlInterval(1, 2), tt), b + ": 2");
    check(s.get_interval(StlInterval(2, 3, false)) == ind(StlInterval(2, 3, false), uu), b + ": 3");
    check(s.get_interval(StlInterval(3, 4)) == ind(StlInterval(3, 4), ff), b + ": 4");
    // a part of a piece, everything and nothing
    check(s.get_interval(StlInterval(1, 2.5)) ==
              ind(StlInterval(1, 2), tt).set(StlInterval(2, 2.5, false, true), uu),
          b + ": 5");
    check(s.get_interval(StlInterval(0, sig_test::kInf)) == all, b + ": 6");
    check(s.get_interval(StlInterval()) == FourValuedSignal::uniform_signal(ii), b + ": 7");
    // random intervals: the observations there, inconclusive elsewhere
    Rng rng(53);
    const FourValuedSignal f = s.to_four_valued();
    for (int i = 0; i < 20; ++i) {
        const StlInterval I = sig_test::random_interval(rng);
        check(sig_test::pointwise(s.get_interval(I),
                                  [&](double t) { return sig_test::member(I, t) ? f.at(t) : ii; }),
              b + ": pointwise");
    }
    // an invalid input is refused (an operand)
    check(test::raises([&s] { s.get_interval(StlInterval(-1, 2)); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid interval");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s.get_interval(StlInterval(1, 4)) == all, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_tentative_kleene_signal_get_interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
