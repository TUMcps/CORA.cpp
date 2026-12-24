// until - the until of two signals over a time interval
//
// The Boolean until is true at t if some t' with t' - t in I has rhs true at t' and this signal
// true at every time strictly between t and t' (at t itself it need not hold): for each pair of a
// run L of this signal and a run R of rhs, the times ((R & closure_right(L)) - I') &
// closure_left(L) are true, I' being I without 0; if I contains 0, the runs of rhs are true too.
// A Kleene until is unknown where the untils of its smallest and largest Boolean signals (unknown
// as false and as true) differ, and their value elsewhere; a four-valued until is inconclusive
// where the Kleene untils of inconclusive as false_ and as true_ differ, and their value elsewhere.
// The time shifts are exact: the result has the value of the until over the reals at every time
// that is a double. A time of the until that is no double is stored as the double below it, and
// the point there has the value of the until at that double.
//
// Syntax:
//           PointSegmentSignal<V> r = s.until(I, rhs);
//
// Inputs:
//           I - the time interval of the until
//           rhs - the right-hand signal
//
// Outputs:
//           r - the until signal
//
// Guarantee: exact
//
// See also: find_intervals, set, to_bool_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/until.m
// CORA: specification/signals/kleeneSignal.m:until
// CORA: specification/signals/fourValuedSignal.m:until
// CORALean: Specification/PointSegmentSignal/Operations/Until.lean
// CORALean: Specification/KleeneSignal/Operations/Until.lean
// CORALean: Specification/FourValuedSignal/Operations/Until.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <cmath>
#include <concepts>
#include <limits>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether I contains 0, compared exactly.
bool aux_contains_zero(const StlInterval &I) {
    return !I.is_empty_object() && I.lower() == 0 && I.left_closed();
}

/// a - b rounded down to a double, and whether it is no double itself (TwoDiff; finite a and b).
std::pair<double, bool> aux_diff_down(double a, double b) {
    const double r = a - b;
    if (!std::isfinite(r)) {
        return {r, false};
    }
    const double bv = a - r, av = r + bv;
    const double error = (a - av) + (bv - b);
    return {error < 0 ? std::nextafter(r, -std::numeric_limits<double>::infinity()) : r,
            error != 0};
}

/// The doubles of the times t - d, t in J and d in delays, clamped at zero: an end that is no
/// double is the double below it, open as a lower end and closed as an upper one.
StlInterval aux_shift(const StlInterval &J, const StlInterval &delays) {
    if (J.is_empty_object() || delays.is_empty_object()) {
        return {};
    }
    // both ends, rounded down
    const auto [lb, lb_inexact] = aux_diff_down(J.lower(), delays.upper());
    const auto [ub, ub_inexact] = aux_diff_down(J.upper(), delays.lower());
    const bool lc = !lb_inexact && J.left_closed() && delays.right_closed();
    const bool rc = ub_inexact || (J.right_closed() && delays.left_closed());
    return lb < 0 ? StlInterval(0, ub, true, rc) : StlInterval(lb, ub, lc, rc);
}

/// The Boolean until of the runs of the left and the right signal over I.
PointSegmentSignal<bool> aux_interval_until(const std::vector<StlInterval> &lhs,
                                            const StlInterval &I,
                                            const std::vector<StlInterval> &rhs) {
    PointSegmentSignal<bool> out = PointSegmentSignal<bool>::uniform_signal(false);
    // the delays without 0 (none for I = [0, 0]): the delay 0 is taken by the runs of rhs below
    const StlInterval delays = !aux_contains_zero(I) ? I
                               : I.upper() > 0 ? StlInterval(0, I.upper(), false, I.right_closed())
                                               : StlInterval();
    for (const StlInterval &L : lhs) {
        for (const StlInterval &R : rhs) {
            // the times t whose witness t' lies in R and is reached through L
            const StlInterval shifted =
                aux_shift(R.and_(L.right_closure()), delays).and_(L.left_closure());
            if (!shifted.is_empty_object()) {
                out = out.set(shifted, true);
            }
        }
    }
    // with the delay 0 the right-hand side is its own witness
    if (aux_contains_zero(I)) {
        for (const StlInterval &R : rhs) {
            out = out.set(R, true);
        }
    }
    return out;
}

/// The Kleene until from the untils of the smallest and largest Boolean signals.
PointSegmentSignal<Kleene> aux_kleene_until(const PointSegmentSignal<Kleene> &lhs,
                                            const StlInterval &I,
                                            const PointSegmentSignal<Kleene> &rhs) {
    const PointSegmentSignal<bool> low =
        lhs.to_bool_signal(false).until(I, rhs.to_bool_signal(false));
    const PointSegmentSignal<bool> high =
        lhs.to_bool_signal(true).until(I, rhs.to_bool_signal(true));
    return priv_zip<Kleene>(
        low, high, [](bool a, bool b) { return a == b ? kleene::from_bool(a) : Kleene::unknown; });
}

/// The four-valued until from the Kleene untils of inconclusive as false_ and as true_.
PointSegmentSignal<FourValued> aux_four_valued_until(const PointSegmentSignal<FourValued> &lhs,
                                                     const StlInterval &I,
                                                     const PointSegmentSignal<FourValued> &rhs) {
    const KleeneSignal low =
        lhs.to_kleene_signal(Kleene::false_).until(I, rhs.to_kleene_signal(Kleene::false_));
    const KleeneSignal high =
        lhs.to_kleene_signal(Kleene::true_).until(I, rhs.to_kleene_signal(Kleene::true_));
    return priv_zip<FourValued>(low, high, [](Kleene a, Kleene b) {
        return a == b ? from_kleene(a) : FourValued::inconclusive;
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V> PointSegmentSignal<V>::until(const StlInterval &I,
                                                   const PointSegmentSignal &rhs) const {
    // check inputs
    InputChecks checks;

    // 1. Boolean: from the runs of true of both signals
    if constexpr (std::same_as<V, bool>) {
        return aux_interval_until(find_intervals(true), I, rhs.find_intervals(true));
    }
    // 2. Kleene: from the untils of the Boolean refinements
    else if constexpr (std::same_as<V, Kleene>) {
        return aux_kleene_until(*this, I, rhs);
    }
    // 3. four-valued: from the untils of the Kleene refinements
    else {
        return aux_four_valued_until(*this, I, rhs);
    }
}

template PointSegmentSignal<bool>
PointSegmentSignal<bool>::until(const StlInterval &, const PointSegmentSignal<bool> &) const;
template KleeneSignal KleeneSignal::until(const StlInterval &, const KleeneSignal &) const;
template FourValuedSignal FourValuedSignal::until(const StlInterval &,
                                                  const FourValuedSignal &) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
