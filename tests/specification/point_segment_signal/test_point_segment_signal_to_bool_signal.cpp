// test_point_segment_signal_to_bool_signal - the Boolean signal of a Kleene signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:toBoolSignal
// PROPERTY: specification/signals/kleeneSignal.m:toBoolSignal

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

/// unknown as the given Boolean value (random signals); without one an unknown time is refused.
void run(const std::string &b) {
    const KleeneSignal k({0, 1}, {Kleene::true_, Kleene::unknown, Kleene::false_, Kleene::false_});
    check(k.to_bool_signal(true) == B({0, 1}, {tt, tt, ff, ff}) &&
              k.to_bool_signal(false) == B({0}, {tt, ff}),
          b + ": CORA's case");
    check(KleeneSignal::uniform_signal(Kleene::true_).to_bool_signal() == B::uniform_signal(tt),
          b + ": no unknown");
    Rng rng(37);
    for (int i = 0; i < 20; ++i) {
        const KleeneSignal s = sig_test::random_signal<Kleene>(rng);
        for (const bool u : {false, true}) {
            check(sig_test::pointwise(s.to_bool_signal(u),
                                      [&](double t) {
                                          return s.at(t) == Kleene::unknown
                                                     ? u
                                                     : s.at(t) == Kleene::true_;
                                      }),
                  b + ": pointwise");
        }
    }
    // an invalid input is refused
    check(test::raises([&k] { k.to_bool_signal(); }, Error::not_defined),
          b + ": unknown without a value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(k.to_bool_signal(true).at(0.5), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_to_bool_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
