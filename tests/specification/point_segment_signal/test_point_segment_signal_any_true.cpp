// test_point_segment_signal_any_true - a value at some time of an interval

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/anyTrue.m
// PROPERTY: specification/signals/@pointSegmentSignal/anyTrue.m
// CORA: specification/signals/@pointSegmentSignal/private/priv_relevantValueIdx.m
// PROPERTY: specification/signals/@pointSegmentSignal/private/priv_relevantValueIdx.m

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

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;
const double kInf = sig_test::kInf;

/// Template: the any over the sample times of I (enough for signals and intervals on the halves).
template <class V>
void run_v(const std::string &b) {
    Rng rng(32);
    for (int i = 0; i < 30; ++i) {
        const PointSegmentSignal<V> s = sig_test::random_signal<V>(rng);
        const StlInterval I = sig_test::random_interval(rng);
        for (const V v : sig_test::all_values<V>()) {
            bool found = false;
            for (const double t : sig_test::times()) {
                if (sig_test::member(I, t)) {
                    found = found || s.at(t) == v;
                }
            }
            check(s.any_true(I, v) == found, b + ": by the samples");
        }
    }
}

/// CORA's cases, the definition on random signals, and a value outside the type refused.
void run(const std::string &b) {
    const B s({0, 1, 3}, {tt, tt, ff, ff, tt, tt});
    check(s.any_true(StlInterval(0, 1)) && !s.any_true(StlInterval(1, 3, true, false), tt),
          b + ": any");
    check(s.all_true(StlInterval(0, 1, true, false)) && !s.all_true(StlInterval(0, 1)),
          b + ": all");
    check(s.any_true(StlInterval(3, kInf)) && s.all_true(StlInterval(), ff) &&
              !s.any_true(StlInterval(), tt),
          b + ": empty");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises(
              [] {
                  KleeneSignal::uniform_signal(Kleene::true_)
                      .any_true(StlInterval(0, 1), static_cast<Kleene>(3));
              },
              Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s.any_true(StlInterval(3, 4)), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_any_true");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
