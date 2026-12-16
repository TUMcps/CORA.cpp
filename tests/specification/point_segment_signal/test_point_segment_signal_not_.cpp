// test_point_segment_signal_not_ - the negation of a logic signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:not
// CORA: specification/signals/fourValuedSignal.m:not
// PROPERTY: specification/signals/kleeneSignal.m:not
// PROPERTY: specification/signals/fourValuedSignal.m:not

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
const bool tt = true, ff = false;

/// Template: the negation at every time, an involution (random signals).
template <class V>
void run_v(const std::string &b) {
    Rng rng(28);
    for (int i = 0; i < 20; ++i) {
        const PointSegmentSignal<V> s = sig_test::random_signal<V>(rng);
        check(sig_test::pointwise(s.not_(), [&](double t) { return not_(s.at(t)); }) &&
                  s.not_().not_() == s,
              b + ": pointwise");
    }
}

/// CORA's Kleene case and the definition; an invalid operand refused.
void run(const std::string &b) {
    const KleeneSignal k({0, 1}, {Kleene::true_, Kleene::unknown, Kleene::false_, Kleene::false_});
    check(k.not_() ==
              KleeneSignal({0, 1}, {Kleene::false_, Kleene::unknown, Kleene::true_, Kleene::true_}),
          b + ": not");
    check(B({0}, {tt, ff}).not_() == B({0}, {ff, tt}), b + ": Boolean");
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused (the operand)
    check(
        test::raises([] { B({0, 1}, {tt, tt, tt, tt}).not_(); }, Error::wrong_input_in_constructor),
        b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(k.not_().not_() == k, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_not_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
