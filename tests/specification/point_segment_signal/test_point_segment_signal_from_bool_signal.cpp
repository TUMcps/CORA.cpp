// test_point_segment_signal_from_bool_signal - the Kleene signal of a Boolean signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:fromBoolSignal
// PROPERTY: specification/signals/kleeneSignal.m:fromBoolSignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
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

/// true_ and false_ where the Boolean signal is true and false (CORA's case and random signals).
void run(const std::string &b) {
    const KleeneSignal k = KleeneSignal::from_bool_signal(B({0, 1}, {tt, ff, ff, tt}));
    check(k == KleeneSignal({0, 1}, {Kleene::true_, Kleene::false_, Kleene::false_, Kleene::true_}),
          b + ": fromBoolSignal");
    Rng rng(23);
    for (int i = 0; i < 20; ++i) {
        const B s = sig_test::random_signal<bool>(rng);
        const KleeneSignal r = KleeneSignal::from_bool_signal(s);
        check(sig_test::pointwise(r, [&](double t) { return kleene::from_bool(s.at(t)); }),
              b + ": pointwise");
    }
    // an invalid input is refused (the operand)
    check(test::raises([] { KleeneSignal::from_bool_signal(B({0, 0}, {tt, ff, tt, ff})); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(KleeneSignal::from_bool_signal(B::uniform_signal(tt)).at(0) == Kleene::true_,
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_from_bool_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
