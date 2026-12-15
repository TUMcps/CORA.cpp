// test_point_segment_signal_from_kleene_signal - the four-valued signal of a Kleene signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:fromKleeneSignal
// PROPERTY: specification/signals/fourValuedSignal.m:fromKleeneSignal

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

/// The Kleene values carried over (random signals).
void run(const std::string &b) {
    Rng rng(24);
    for (int i = 0; i < 20; ++i) {
        const KleeneSignal s = sig_test::random_signal<Kleene>(rng);
        const FourValuedSignal r = FourValuedSignal::from_kleene_signal(s);
        check(sig_test::pointwise(r, [&](double t) { return from_kleene(s.at(t)); }),
              b + ": pointwise");
    }
    // an invalid input is refused (the operand)
    check(test::raises(
              [] {
                  FourValuedSignal::from_kleene_signal(
                      KleeneSignal({1}, {Kleene::true_, Kleene::true_}));
              },
              Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(FourValuedSignal::from_kleene_signal(KleeneSignal::uniform_signal(Kleene::unknown))
                      .at(1) == FourValued::unknown,
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_from_kleene_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
