// test_tentative_kleene_signal_observe - one more observation

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:observe
// PROPERTY: specification/signals/tentativeKleeneSignal.m:observe

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
using TKS = TentativeKleeneSignal;
const FourValued uu = FourValued::unknown, ii = FourValued::inconclusive;

/// CORA's signal: can be true on [1, 3), can be false on (2, 4].
TKS sample() {
    return {B::indicator(StlInterval(1, 3, true, false), true, false),
            B::indicator(StlInterval(2, 4, false, true), true, false)};
}

/// CORA's sequence of observations; on random ones, each adds to what can be true or false.
void run(const std::string &b) {
    const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;
    const std::vector<std::pair<StlInterval, Kleene>> obs{{StlInterval(0, 1), kt},
                                                          {StlInterval(1, 2), ku},
                                                          {StlInterval(2, 3), kf},
                                                          {StlInterval(3, 4), kt},
                                                          {StlInterval(0, 3, false), kf},
                                                          {StlInterval(0), kt},
                                                          {StlInterval(2.5, 3.5, false, true), ku}};
    TKS s = TKS::empty_signal();
    B et = B::uniform_signal(false), ef = B::uniform_signal(false);
    for (const auto &[I, v] : obs) {
        s = s.observe(I, v);
        et = v != kf ? et.set(I, true) : et;
        ef = v != kt ? ef.set(I, true) : ef;
        check(s.can_be_true() == et && s.can_be_false() == ef, b + ": CORA's sequence");
    }
    // a contradiction and random observations
    check(sample().observe(StlInterval(0, 1), kf).to_four_valued().at(1) == uu,
          b + ": a contradiction is unknown");
    Rng rng(51);
    TKS r = TKS::empty_signal();
    for (int i = 0; i < 20; ++i) {
        const StlInterval I = sig_test::random_interval(rng);
        const Kleene v = sig_test::all_values<Kleene>()[static_cast<std::size_t>(i % 3)];
        const FourValuedSignal before = r.to_four_valued();
        r = r.observe(I, v);
        check(sig_test::pointwise(r.to_four_valued(),
                                  [&](double t) {
                                      if (!sig_test::member(I, t)) {
                                          return before.at(t);
                                      }
                                      const FourValued w = from_kleene(v), o = before.at(t);
                                      return o == ii || o == w ? w : uu;
                                  }),
              b + ": adds the observation");
    }
    // an invalid input is refused
    check(
        test::raises([] { TKS::empty_signal().observe(StlInterval(0, 1), static_cast<Kleene>(3)); },
                     Error::wrong_value),
        b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(TKS::empty_signal().observe(StlInterval(0, 1), kt).can_be_true().at(1),
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_tentative_kleene_signal_observe");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
