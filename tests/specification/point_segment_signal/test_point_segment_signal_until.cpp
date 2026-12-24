// test_point_segment_signal_until - the until of two logic signals over a time interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/until.m
// CORA: specification/signals/kleeneSignal.m:until
// CORA: specification/signals/fourValuedSignal.m:until
// PROPERTY: specification/signals/@pointSegmentSignal/until.m
// PROPERTY: specification/signals/kleeneSignal.m:until
// PROPERTY: specification/signals/fourValuedSignal.m:until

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

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;

/// The Kleene or four-valued value of the Boolean untils of the refinements, by brute force.
template <class V>
V refined(const PointSegmentSignal<V> &lhs, const StlInterval &I, const PointSegmentSignal<V> &rhs,
          double t) {
    if constexpr (std::is_same_v<V, Kleene>) {
        const bool lo =
            sig_test::until_at(lhs.to_bool_signal(false), I, rhs.to_bool_signal(false), t);
        const bool hi =
            sig_test::until_at(lhs.to_bool_signal(true), I, rhs.to_bool_signal(true), t);
        return lo == hi ? kleene::from_bool(lo) : Kleene::unknown;
    } else {
        const Kleene lo = refined(lhs.to_kleene_signal(Kleene::false_), I,
                                  rhs.to_kleene_signal(Kleene::false_), t);
        const Kleene hi =
            refined(lhs.to_kleene_signal(Kleene::true_), I, rhs.to_kleene_signal(Kleene::true_), t);
        return lo == hi ? from_kleene(lo) : FourValued::inconclusive;
    }
}

/// CORA's Kleene and four-valued cases: the intervals of true_, unknown and false_ (and
/// inconclusive).
void run_cora(const std::string &b) {
    const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;
    const KleeneSignal rhs = KleeneSignal::indicator(StlInterval(0, 1, true, false), ku, kf)
                                 .set(StlInterval(1, 1.5, true, false), kt)
                                 .set(StlInterval(1.5, 2, true, false), kf)
                                 .set(StlInterval(2, 3, true, false), kt)
                                 .set(StlInterval(3, 5, true, false), kf);
    const KleeneSignal r1 = KleeneSignal::indicator(StlInterval(0, 5, true, false), kt, kf)
                                .until(StlInterval(0, 1), rhs);
    check(r1.find_intervals(kt) == std::vector<StlInterval>{StlInterval(0, 3, true, false)} &&
              r1.find_intervals(ku).empty() &&
              r1.find_intervals(kf) == std::vector<StlInterval>{StlInterval(3, sig_test::kInf)},
          b + ": Kleene 1");
    const KleeneSignal r2 = KleeneSignal::indicator(StlInterval(0, 1, true, false), ku, kf)
                                .set(StlInterval(1, 5, true, false), kt)
                                .until(StlInterval(0, 1), rhs);
    check(r2.find_intervals(kt) == std::vector<StlInterval>{StlInterval(1, 3, true, false)} &&
              r2.find_intervals(ku) == std::vector<StlInterval>{StlInterval(0, 1, true, false)},
          b + ": Kleene 2");
    // the four-valued case
    const FourValued ft = FourValued::true_, fu = FourValued::unknown, ff4 = FourValued::false_,
                     fi = FourValued::inconclusive;
    const FourValuedSignal frhs =
        FourValuedSignal::indicator(StlInterval(0, 1, true, false), fu, fi)
            .set(StlInterval(1, 1.5, true, false), ft)
            .set(StlInterval(1.5, 2, true, false), ff4)
            .set(StlInterval(2, 3, true, false), ft)
            .set(StlInterval(3, 5, true, false), ff4);
    const FourValuedSignal f1 = FourValuedSignal::indicator(StlInterval(0, 5, true, false), ft, fi)
                                    .until(StlInterval(0, 1), frhs);
    check(f1.find_intervals(ft) == std::vector<StlInterval>{StlInterval(0, 3, true, false)} &&
              f1.find_intervals(fu).empty() &&
              f1.find_intervals(ff4) == std::vector<StlInterval>{StlInterval(3, 4, true, false)} &&
              f1.find_intervals(fi) == std::vector<StlInterval>{StlInterval(4, sig_test::kInf)},
          b + ": four-valued 1");
}

/// Template: the until at every sample time by its definition (random signals and intervals).
template <class V>
void run_v(const std::string &b) {
    Rng rng(39);
    for (int i = 0; i < 12; ++i) {
        const PointSegmentSignal<V> l = sig_test::random_signal<V>(rng),
                                    r = sig_test::random_signal<V>(rng);
        const StlInterval I = sig_test::random_interval(rng);
        const PointSegmentSignal<V> u = l.until(I, r);
        for (const double t : sig_test::times()) {
            if constexpr (std::is_same_v<V, bool>) {
                check(u.at(t) == sig_test::until_at(l, I, r, t), b + ": Boolean by definition");
            } else {
                check(u.at(t) == refined(l, I, r, t), b + ": by the refinements");
            }
        }
    }
}

/// CORA's Boolean cases, the Kleene and four-valued ones, and the definition on random signals.
void run(const std::string &b) {
    const B l1({0, 1, 3}, {tt, tt, ff, ff, tt, tt}), r1({0, 4, 6}, {tt, tt, ff, ff, tt, tt});
    check(l1.until(StlInterval(0, 1, true), r1) == B({0, 4, 5}, {tt, tt, ff, ff, tt, tt}),
          b + ": 1");
    check(l1.until(StlInterval(0, 1, false), r1) ==
              B({0, 1, 3, 4, 5}, {tt, tt, ff, ff, tt, tt, ff, ff, ff, tt}),
          b + ": 2");
    // CORA's signals of two time points
    const B l2({0, 2}, {ff, ff, tt, tt}), r2({0, 2}, {tt, tt, ff, ff});
    check(l2.until(StlInterval(0, 1, true), r2) == B({0, 2}, {tt, tt, ff, ff}), b + ": 3");
    check(l2.until(StlInterval(0, 1, false), r2) == B({0}, {ff, ff}), b + ": 4");
    check(B({0, 2}, {ff, tt, ff, ff}).until(StlInterval(0, 3, true), B({0, 2}, {ff, ff, tt, tt})) ==
              B({0}, {tt, tt}),
          b + ": 5");
    // intervals away from 0
    check(l2.until(StlInterval(1, 3, true), B({0, 2, 5}, {tt, tt, ff, ff, ff, tt})) ==
              B({0, 2}, {ff, ff, ff, tt}),
          b + ": 6");
    check(l2.until(StlInterval(1, 3, true), B({0, 2, 5}, {tt, tt, ff, ff, tt, tt})) ==
              B({0, 2}, {ff, ff, tt, tt}),
          b + ": 7");
    check(l2.until(StlInterval(1, 3, true, false), B({0, 2, 5}, {tt, tt, ff, ff, tt, tt})) ==
              B({0, 2}, {ff, ff, ff, tt}),
          b + ": 8");
    check(l2.until(StlInterval(0), r2) == r2, b + ": [0, 0] is the right-hand side");
    // the end 1.25 - 2^-60 is no double: the until is false at 1.25, not so with rounded shifts
    const B near = l1.uniform_signal(true).until(StlInterval(0x1p-60, 0.25),
                                                 B::indicator(StlInterval(1, 1.25), true, false));
    check(near.at(0.75) && near.at(std::nextafter(1.25, 0.0)) && !near.at(1.25),
          b + ": exact shifts");
    run_cora(b);
    run_v<bool>(b);
    run_v<Kleene>(b);
    run_v<FourValued>(b);
    // an invalid input is refused (the operand)
    check(test::raises([&l1] { l1.until(StlInterval(0, 1), B({0}, {tt})); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(l1.until(StlInterval(0, 1, true), r1) == B({0, 4, 5}, {tt, tt, ff, ff, tt, tt}),
              b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_until");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
