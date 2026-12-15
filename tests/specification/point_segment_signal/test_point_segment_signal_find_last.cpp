// test_point_segment_signal_find_last - the last time of a value of a logic signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/findLast.m
// PROPERTY: specification/signals/@pointSegmentSignal/findLast.m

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

/// Template: no later sample time has the value, and the end is attained iff closed.
template <class V>
void run_v(const std::string &b) {
    Rng rng(31);
    for (int i = 0; i < 20; ++i) {
        const PointSegmentSignal<V> s = sig_test::random_signal<V>(rng);
        for (const V v : sig_test::all_values<V>()) {
            const StlEndpoint e = s.find_last(v);
            for (const double t : sig_test::times()) {
                check(t <= e.value || s.at(t) != v, b + ": nothing later");
            }
            check(!e.closed || s.at(e.value) == v, b + ": closed means attained");
        }
    }
}

/// CORA's cases, the definition on random signals, and a value outside the type refused.
void run(const std::string &b) {
    const auto same = [](StlEndpoint e, double t, bool c) { return e.value == t && e.closed == c; };
    check(same(B({0}, {tt, ff}).find_last(tt), 0, true) &&
              same(B({0}, {tt, ff}).find_last(ff), kInf, false),
          b + ": 1");
    check(same(B({0}, {tt, tt}).find_last(tt), kInf, false) &&
              same(B({0}, {tt, tt}).find_last(ff), 0, false),
          b + ": 2");
    check(same(B({0, 1}, {tt, ff, tt, ff}).find_last(tt), 1, true), b + ": 3");
    check(same(B({0, 1}, {tt, tt, ff, ff}).find_last(tt), 1, false), b + ": 4");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises(
              [] { KleeneSignal::uniform_signal(Kleene::true_).find_last(static_cast<Kleene>(3)); },
              Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B({0}, {tt, ff}).find_last(tt).closed, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_find_last");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
