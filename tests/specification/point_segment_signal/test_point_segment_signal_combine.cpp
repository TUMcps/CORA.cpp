// test_point_segment_signal_combine - an operation on the values of several logic signals

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/combine.m
// CORA: specification/signals/kleeneSignal.m:combine
// CORA: specification/signals/fourValuedSignal.m:combine
// PROPERTY: specification/signals/@pointSegmentSignal/combine.m
// PROPERTY: specification/signals/kleeneSignal.m:combine
// PROPERTY: specification/signals/fourValuedSignal.m:combine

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

/// Template: the operation at every time on random signals (a majority-like rule on three).
template <class V>
void run_v(const std::string &b) {
    Rng rng(25);
    // the value, not v[..]: libc++ returns a reference into the vector for bool
    const auto op = [](const std::vector<V> &v) -> V { return v[0] == v[1] ? v[2] : v[0]; };
    for (int i = 0; i < 20; ++i) {
        const std::vector<PointSegmentSignal<V>> s{sig_test::random_signal<V>(rng),
                                                   sig_test::random_signal<V>(rng),
                                                   sig_test::random_signal<V>(rng)};
        const PointSegmentSignal<V> r = PointSegmentSignal<V>::combine(op, s);
        check(sig_test::pointwise(
                  r, [&](double t) { return op({s[0].at(t), s[1].at(t), s[2].at(t)}); }),
              b + ": pointwise");
    }
}

/// CORA's exclusive or, the definition on random signals, and no signal or no operation refused.
void run(const std::string &b) {
    const auto x = [](const std::vector<bool> &v) { return v[0] != v[1]; };
    check(B::combine(x, {B({0, 1}, {tt, tt, ff, ff}), B({0, 2}, {tt, tt, ff, ff})}) ==
              B({0, 1, 2}, {ff, ff, tt, tt, ff, ff}),
          b + ": xor");
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused
    check(test::raises([&x] { B::combine(x, {}); }, Error::wrong_value), b + ": no signal");
    check(test::raises([] { B::combine(nullptr, {B::uniform_signal(tt)}); }, Error::wrong_value),
          b + ": no operation");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B::combine(x, {B::uniform_signal(tt), B::uniform_signal(ff)}).at(0),
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_combine");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
