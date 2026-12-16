// test_point_segment_signal_point_segment_signal - the construction of a logic signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/pointSegmentSignal.m
// CORA: specification/signals/kleeneSignal.m:kleeneSignal
// CORA: specification/signals/fourValuedSignal.m:fourValuedSignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;
const double kInf = sig_test::kInf;

/// Valid signals read back their values; arrays that are no minimal signal are refused.
void run(const std::string &b) {
    const B s({0, 1, 3}, {tt, tt, ff, ff, tt, tt});
    check(s.at(0) && s.at(0.5) && !s.at(1) && !s.at(2) && s.at(3) && s.at(10), b + ": values");
    check(s.time_points().size() == 3 && s.values().size() == 6, b + ": accessors");
    const KleeneSignal k({0, 2}, {Kleene::unknown, Kleene::true_, Kleene::false_, Kleene::false_});
    check(k.at(0) == Kleene::unknown && k.at(1) == Kleene::true_ && k.at(2) == Kleene::false_,
          b + ": Kleene");
    const FourValuedSignal f({0}, {FourValued::inconclusive, FourValued::true_});
    check(f.at(0) == FourValued::inconclusive && f.at(4) == FourValued::true_, b + ": four-valued");
    // an invalid input is refused
    check(test::raises([] { B({0, 1}, {tt, ff, ff}); }, Error::wrong_input_in_constructor),
          b + ": 2n values");
    check(test::raises([] { B({1}, {tt, ff}); }, Error::wrong_input_in_constructor),
          b + ": first point not 0");
    check(test::raises([] { B({0, 2, 1}, {tt, ff, tt, ff, tt, ff}); },
                       Error::wrong_input_in_constructor),
          b + ": decreasing");
    check(test::raises([] { B({0, 1}, {tt, ff, ff, ff}); }, Error::wrong_input_in_constructor),
          b + ": not minimal");
    check(test::raises([] { B({0, kInf}, {tt, ff, tt, ff}); }, Error::wrong_input_in_constructor),
          b + ": infinite");
    check(test::raises([] { KleeneSignal({0}, {static_cast<Kleene>(5), Kleene::true_}); },
                       Error::wrong_input_in_constructor),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B({0, 1}, {tt, ff, ff, ff}).at(2) == ff, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_point_segment_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
