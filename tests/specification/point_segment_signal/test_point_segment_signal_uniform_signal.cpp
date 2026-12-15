// test_point_segment_signal_uniform_signal - the logic signal of one value at every time

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:uniformSignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;

/// The value everywhere; a value outside the type refused.
void run(const std::string &b) {
    const FourValuedSignal s = FourValuedSignal::uniform_signal(FourValued::inconclusive);
    check(s.time_points().size() == 1 && s.at(0) == FourValued::inconclusive &&
              s.at(7) == FourValued::inconclusive,
          b + ": uniform");
    check(B::uniform_signal(tt).all_true() && !B::uniform_signal(ff).any_true(), b + ": Boolean");
    // an invalid input is refused
    check(test::raises([] { FourValuedSignal::uniform_signal(static_cast<FourValued>(9)); },
                       Error::wrong_value),
          b + ": no four-valued value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B::uniform_signal(tt).at(3), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_uniform_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
