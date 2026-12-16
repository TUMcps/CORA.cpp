// test_tentative_kleene_signal_set_invalid - the observations on an interval removed

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:setInvalid
// PROPERTY: specification/signals/tentativeKleeneSignal.m:setInvalid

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
const FourValued ii = FourValued::inconclusive;

/// CORA's signal: can be true on [1, 3), can be false on (2, 4].
TKS sample() {
    return {B::indicator(StlInterval(1, 3, true, false), true, false),
            B::indicator(StlInterval(2, 4, false, true), true, false)};
}

/// CORA's case; on random intervals inconclusive there and unchanged elsewhere.
void run(const std::string &b) {
    const TKS s = sample().set_invalid(StlInterval(2, 3, false));
    check(s.can_be_true() == B::indicator(StlInterval(1, 2), true, false) &&
              s.can_be_false() == B::indicator(StlInterval(3, 4), true, false),
          b + ": CORA's case");
    Rng rng(52);
    const FourValuedSignal f = sample().to_four_valued();
    for (int i = 0; i < 20; ++i) {
        const StlInterval I = sig_test::random_interval(rng);
        check(sig_test::pointwise(sample().set_invalid(I).to_four_valued(),
                                  [&](double t) { return sig_test::member(I, t) ? ii : f.at(t); }),
              b + ": pointwise");
    }
    // an invalid input is refused (an operand)
    check(test::raises([] { sample().set_invalid(StlInterval(-1, 2)); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid interval");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(sample().set_invalid(StlInterval(0, 10)).to_four_valued().at(2) == ii,
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_tentative_kleene_signal_set_invalid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
