// test_point_segment_signal_find_intervals - the time intervals of a value of a signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/findIntervals.m
// CORA: specification/signals/kleeneSignal.m:findIntervals
// CORA: specification/signals/fourValuedSignal.m:findIntervals
// PROPERTY: specification/signals/@pointSegmentSignal/findIntervals.m
// PROPERTY: specification/signals/kleeneSignal.m:findIntervals
// PROPERTY: specification/signals/fourValuedSignal.m:findIntervals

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

/// Template: the intervals cover exactly the times of the value and do not touch (random signals).
template <class V>
void run_v(const std::string &b) {
    Rng rng(30);
    for (int i = 0; i < 20; ++i) {
        const PointSegmentSignal<V> s = sig_test::random_signal<V>(rng);
        for (const V v : sig_test::all_values<V>()) {
            const std::vector<StlInterval> found = s.find_intervals(v);
            for (const double t : sig_test::times()) {
                bool in = false;
                for (const StlInterval &I : found) {
                    in = in || sig_test::member(I, t);
                }
                check(in == (s.at(t) == v), b + ": cover");
            }
            for (std::size_t k = 0; k + 1 < found.size(); ++k) {
                check(found[k].upper() < found[k + 1].lower() ||
                          (found[k].upper() == found[k + 1].lower() && !found[k].right_closed() &&
                           !found[k + 1].left_closed()),
                      b + ": maximal");
            }
        }
    }
}

/// CORA's cases, the definition on random signals, and a value outside the type refused.
void run(const std::string &b) {
    const B s({0, 1, 3}, {tt, tt, ff, ff, tt, tt});
    const std::vector<StlInterval> t = s.find_intervals(tt), f = s.find_intervals(ff);
    check(t.size() == 2 && t[0] == StlInterval(0, 1, true, false) && t[1] == StlInterval(3, kInf),
          b + ": true");
    check(f.size() == 1 && f[0] == StlInterval(1, 3, true, false), b + ": false");
    check(B::uniform_signal(ff).find_intervals().empty(), b + ": none");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(
        test::raises(
            [] {
                KleeneSignal::uniform_signal(Kleene::true_).find_intervals(static_cast<Kleene>(3));
            },
            Error::wrong_value),
        b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s.find_intervals(ff).size() == 1, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_find_intervals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
