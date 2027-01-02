// test_point_segment_signal_at - the value of a logic signal at a time

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:at
// CORA: specification/signals/fourValuedSignal.m:at
// PROPERTY: specification/signals/kleeneSignal.m:at
// PROPERTY: specification/signals/fourValuedSignal.m:at
// CORA: specification/signals/@pointSegmentSignal/private/priv_atIdx.m
// PROPERTY: specification/signals/@pointSegmentSignal/private/priv_atIdx.m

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

/// Template: the value at a time point is its value, between two points the one after it.
template <class V>
void run_v(const std::string &b) {
    Rng rng(21);
    for (int k = 0; k < 20; ++k) {
        const PointSegmentSignal<V> s = sig_test::random_signal<V>(rng);
        const std::vector<double> &t = s.time_points();
        for (std::size_t i = 0; i < t.size(); ++i) {
            const double next = i + 1 < t.size() ? t[i + 1] : t[i] + 2;
            check(s.at(t[i]) == s.values()[2 * i] &&
                      s.at((t[i] + next) / 2) == s.values()[2 * i + 1],
                  b + ": at a point and after it");
        }
    }
}

/// The values of CORA's test, the definition on random signals, and a negative time refused.
void run(const std::string &b) {
    const KleeneSignal k =
        KleeneSignal::indicator(StlInterval(1, 2, false, true), Kleene::unknown, Kleene::true_);
    check(k.at(0) == Kleene::true_ && k.at(1) == Kleene::true_ && k.at(1.5) == Kleene::unknown &&
              k.at(2) == Kleene::unknown && k.at(2.5) == Kleene::true_,
          b + ": Kleene");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises([&k] { k.at(-1); }, Error::wrong_value), b + ": a negative time");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(k.at(1.5) == Kleene::unknown, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_at");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
