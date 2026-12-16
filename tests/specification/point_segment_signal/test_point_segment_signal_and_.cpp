// test_point_segment_signal_and_ - the conjunction of several logic signals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:and_
// CORA: specification/signals/fourValuedSignal.m:and_
// PROPERTY: specification/signals/kleeneSignal.m:and_
// PROPERTY: specification/signals/fourValuedSignal.m:and_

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
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;

/// Template: the conjunction of the values at every time (random signals, one to three of them).
template <class V>
void run_v(const std::string &b) {
    Rng rng(26);
    for (int i = 0; i < 20; ++i) {
        std::vector<PointSegmentSignal<V>> s{sig_test::random_signal<V>(rng)};
        for (int k = 0; k < i % 3; ++k) {
            s.push_back(sig_test::random_signal<V>(rng));
        }
        const PointSegmentSignal<V> r = PointSegmentSignal<V>::and_(s);
        check(sig_test::pointwise(r,
                                  [&](double t) {
                                      V v = s[0].at(t);
                                      for (const PointSegmentSignal<V> &x : s) {
                                          v = and_(v, x.at(t));
                                      }
                                      return v;
                                  }),
              b + ": pointwise");
    }
}

/// The definition on random signals, Boolean values by their own operator; no signal refused.
void run(const std::string &b) {
    const B a({0, 1}, {tt, tt, ff, ff}), c({0, 2}, {ff, tt, tt, ff});
    check(sig_test::pointwise(B::and_({a, c}), [&](double t) { return a.at(t) && c.at(t); }),
          b + ": Boolean");
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises([] { KleeneSignal::and_({}); }, Error::wrong_value), b + ": no signal");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B::and_({a}) == a, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_and_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
