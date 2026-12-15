// test_point_segment_signal_set - a logic signal with a value on a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/set.m
// CORA: specification/signals/kleeneSignal.m:set
// CORA: specification/signals/fourValuedSignal.m:set
// PROPERTY: specification/signals/@pointSegmentSignal/set.m
// PROPERTY: specification/signals/kleeneSignal.m:set
// PROPERTY: specification/signals/fourValuedSignal.m:set

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;

/// Template: value on I, the signal's own value elsewhere (random signals and intervals).
template <class V>
void run_v(const std::string &b) {
    Rng rng(29);
    const std::vector<V> vals = sig_test::all_values<V>();
    for (int i = 0; i < 30; ++i) {
        const PointSegmentSignal<V> s = sig_test::random_signal<V>(rng);
        const StlInterval I = sig_test::random_interval(rng);
        const V v = vals[static_cast<std::size_t>(i) % vals.size()];
        check(sig_test::pointwise(s.set(I, v),
                                  [&](double t) { return sig_test::member(I, t) ? v : s.at(t); }),
              b + ": pointwise");
    }
}

/// CORA's cases, the definition on random signals, and a value outside the type refused.
void run(const std::string &b) {
    const B s({0, 1, 3}, {tt, tt, ff, ff, tt, tt});
    check(s.set(StlInterval(1, 3), tt) == B({0}, {tt, tt}), b + ": fills the gap");
    check(s.set(StlInterval(2, 4, false, true), ff) == B({0, 1, 4}, {tt, tt, ff, ff, ff, tt}),
          b + ": (2,4]");
    check(s.set(StlInterval(), ff) == s, b + ": empty");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises(
              [] {
                  KleeneSignal::uniform_signal(Kleene::true_)
                      .set(StlInterval(0, 1), static_cast<Kleene>(3));
              },
              Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s.set(StlInterval(1, 3), tt).at(2), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
