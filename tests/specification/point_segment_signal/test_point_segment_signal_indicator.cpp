// test_point_segment_signal_indicator - the logic signal of a value on a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/indicator.m
// CORA: specification/signals/kleeneSignal.m:indicator
// CORA: specification/signals/fourValuedSignal.m:indicator
// PROPERTY: specification/signals/@pointSegmentSignal/indicator.m
// PROPERTY: specification/signals/kleeneSignal.m:indicator
// PROPERTY: specification/signals/fourValuedSignal.m:indicator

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
const double kInf = sig_test::kInf;

/// Template: val exactly at the times of random intervals, default_value elsewhere.
template <class V>
void run_v(const std::string &b) {
    Rng rng(22);
    const std::vector<V> vals = sig_test::all_values<V>();
    for (int k = 0; k < 30; ++k) {
        const StlInterval I = sig_test::random_interval(rng);
        const V v = vals[static_cast<std::size_t>(k) % vals.size()];
        const V d = vals[static_cast<std::size_t>(k / 2) % vals.size()];
        const PointSegmentSignal<V> s = PointSegmentSignal<V>::indicator(I, v, d);
        check(sig_test::pointwise(s, [&](double t) { return sig_test::member(I, t) ? v : d; }),
              b + ": pointwise");
    }
}

/// CORA's cases, the definition on random intervals, and a value outside the type refused.
void run(const std::string &b) {
    check(B::indicator(StlInterval(3, 4, true, true), tt, ff) ==
              B({0, 3, 4}, {ff, ff, tt, tt, tt, ff}),
          b + ": [3,4]");
    check(B::indicator(StlInterval(3, 4, false, true), tt, ff) ==
              B({0, 3, 4}, {ff, ff, ff, tt, tt, ff}),
          b + ": (3,4]");
    check(B::indicator(StlInterval(3, 4, true, false), tt, ff) ==
              B({0, 3, 4}, {ff, ff, tt, tt, ff, ff}),
          b + ": [3,4)");
    check(B::indicator(StlInterval(3, 4, false, false), tt, ff) ==
              B({0, 3, 4}, {ff, ff, ff, tt, ff, ff}),
          b + ": (3,4)");
    // other values, empty and unbounded intervals
    check(B::indicator(StlInterval(3, 4), ff, tt) == B({0, 3, 4}, {tt, tt, ff, ff, ff, tt}),
          b + ": negated");
    check(B::indicator(StlInterval(3, 4), tt, tt) == B({0}, {tt, tt}), b + ": one value");
    check(B::indicator(StlInterval(), tt, ff) == B({0}, {ff, ff}), b + ": empty");
    check(B::indicator(StlInterval(0, kInf), tt, ff) == B({0}, {tt, tt}), b + ": everything");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises(
              [] {
                  KleeneSignal::indicator(StlInterval(0, 1), static_cast<Kleene>(4), Kleene::true_);
              },
              Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B::indicator(StlInterval(1), tt, ff).at(1), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_indicator");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
