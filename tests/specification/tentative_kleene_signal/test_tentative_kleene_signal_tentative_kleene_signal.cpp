// test_tentative_kleene_signal_tentative_kleene_signal - the construction of the observations

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:tentativeKleeneSignal
// CORA: specification/signals/tentativeKleeneSignal.m:emptySignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
using TKS = TentativeKleeneSignal;

/// CORA's signal: can be true on [1, 3), can be false on (2, 4].
TKS sample() {
    return {B::indicator(StlInterval(1, 3, true, false), true, false),
            B::indicator(StlInterval(2, 4, false, true), true, false)};
}

/// The two signals read back; the empty signal has observed nothing (CORA's test).
void run(const std::string &b) {
    const TKS s = sample();
    check(s.can_be_true() == B::indicator(StlInterval(1, 3, true, false), true, false),
          b + ": can be true");
    const TKS e = TKS::empty_signal();
    check(e.can_be_true() == B::uniform_signal(false) &&
              e.can_be_false() == B::uniform_signal(false),
          b + ": empty");
    // an invalid input is refused (an operand)
    check(test::raises([] { TKS(B({0}, {true}), B::uniform_signal(false)); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(TKS::empty_signal().can_be_true().at(1) == false, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_tentative_kleene_signal_tentative_kleene_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
