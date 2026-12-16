// test_tentative_kleene_signal_basic - the four-valued reading of collected observations

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the test of members that CORA keeps private or has no file for

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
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
const FourValued tt = FourValued::true_, uu = FourValued::unknown, ff = FourValued::false_,
                 ii = FourValued::inconclusive;

/// CORA's signal: can be true on [1, 3), can be false on (2, 4].
TKS sample() {
    return {B::indicator(StlInterval(1, 3, true, false), true, false),
            B::indicator(StlInterval(2, 4, false, true), true, false)};
}

/// true_, false_, unknown and inconclusive where one, the other, both and neither were observed.
void run(const std::string &b) {
    const FourValuedSignal f = sample().to_four_valued();
    check(f.at(0) == ii && f.at(1) == tt && f.at(2) == tt && f.at(2.5) == uu && f.at(3) == ff &&
              f.at(4) == ff && f.at(5) == ii,
          b + ": values");
    // an invalid input is refused (an operand)
    check(
        test::raises(
            [] {
                TKS(B::uniform_signal(false), B({0, 0}, {true, true, true, true})).to_four_valued();
            },
            Error::wrong_input_in_constructor),
        b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(TKS::empty_signal().to_four_valued().at(0) == ii, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_tentative_kleene_signal_basic");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
