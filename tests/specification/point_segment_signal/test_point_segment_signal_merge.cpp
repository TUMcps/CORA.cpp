// test_point_segment_signal_merge - a signal overwritten where another is conclusive

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:merge
// PROPERTY: specification/signals/fourValuedSignal.m:merge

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

/// CORA's case; on random signals other's value where conclusive, this one's elsewhere.
void run(const std::string &b) {
    const FourValued T = FourValued::true_, F = FourValued::false_, I = FourValued::inconclusive;
    const FourValuedSignal a = FourValuedSignal::indicator(StlInterval(0, 2), T, I);
    const FourValuedSignal c = FourValuedSignal::indicator(StlInterval(1, 3), F, I);
    check(a.merge(c) == FourValuedSignal({0, 1, 3}, {T, T, F, F, F, I}), b + ": merge");
    Rng rng(36);
    for (int i = 0; i < 20; ++i) {
        const FourValuedSignal x = sig_test::random_signal<FourValued>(rng),
                               y = sig_test::random_signal<FourValued>(rng);
        check(sig_test::pointwise(x.merge(y),
                                  [&](double t) { return y.at(t) == I ? x.at(t) : y.at(t); }),
              b + ": pointwise");
    }
    // an invalid input is refused (the operand)
    check(test::raises([&a] { a.merge(FourValuedSignal({0, 0}, {T, F, T, F})); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(a.merge(a) == a, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_merge");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
