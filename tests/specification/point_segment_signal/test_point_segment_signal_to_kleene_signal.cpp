// test_point_segment_signal_to_kleene_signal - the Kleene signal of a four-valued signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:toKleeneSignal
// PROPERTY: specification/signals/fourValuedSignal.m:toKleeneSignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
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

/// inconclusive as the given Kleene value (random signals); without one an inconclusive time and a
/// value outside Kleene are refused.
void run(const std::string &b) {
    const FourValuedSignal f({0, 1}, {FourValued::true_, FourValued::inconclusive,
                                      FourValued::unknown, FourValued::unknown});
    check(
        f.to_kleene_signal(Kleene::false_) ==
            KleeneSignal({0, 1}, {Kleene::true_, Kleene::false_, Kleene::unknown, Kleene::unknown}),
        b + ": CORA's case");
    Rng rng(38);
    for (int i = 0; i < 20; ++i) {
        const FourValuedSignal s = sig_test::random_signal<FourValued>(rng);
        for (const Kleene u : sig_test::all_values<Kleene>()) {
            check(sig_test::pointwise(s.to_kleene_signal(u),
                                      [&](double t) {
                                          const FourValued v = s.at(t);
                                          return v == FourValued::inconclusive ? u
                                                 : v == FourValued::true_      ? Kleene::true_
                                                 : v == FourValued::false_     ? Kleene::false_
                                                                               : Kleene::unknown;
                                      }),
                  b + ": pointwise");
        }
    }
    // an invalid input is refused
    check(test::raises([&f] { f.to_kleene_signal(); }, Error::not_defined),
          b + ": inconclusive without a value");
    check(test::raises([&f] { f.to_kleene_signal(static_cast<Kleene>(5)); }, Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(f.to_kleene_signal(Kleene::true_).at(0.5) == Kleene::true_, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_to_kleene_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
