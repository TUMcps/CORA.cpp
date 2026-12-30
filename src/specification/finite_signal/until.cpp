// until - the until of two finite signals over a time interval
//
// The until is half-open (docs/cora-differences.md, The until): at t some t' with t' - t in I
// has rhs at least up, and this signal is at least up on [t, t'). The result is up on the pieces
// ((L & R) - I) & L of the pairs of a run L of this signal and a run R of rhs (the closed
// intervals of the cells at least up, find_intervals), each intersection empty when its lower
// bound exceeds the upper one by more than the machine epsilon, and used when its upper bound
// exceeds the lower one; if I contains 0, also where rhs is at least up; low elsewhere. So I =
// [0, 0] gives rhs. A cell cannot hold one instant: where the only witnesses end a run of this
// signal, a delay above 0 away, the last such instant is low (evaluate_signal keeps it). Both
// signals must have one duration (Error::wrong_value otherwise); I is read by its bounds.
//
// Syntax:
//           FiniteSignal<V> r = s.until(I, rhs);
//           FiniteSignal<V> r = s.until(I, rhs, low);
//           FiniteSignal<V> r = s.until(I, rhs, low, up);
//
// Inputs:
//           I - the time interval of the until (its bounds)
//           rhs - the right-hand signal, of the same duration
//           low - the value where there is no witness; optional, default: false
//           up - the value of a witness, and the least value a run holds; optional, default: true
//
// Outputs:
//           r - the until signal
//
// Guarantee: inner
//
// See also: find_intervals, indicator

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/until.m
// CORALean: Specification/FiniteSignal/Operations/Until.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of FiniteSignal::until are wrong.
template <TruthValue V>
void aux_check_inputs(const StlInterval &I, double d1, double d2, V low, V up) {
    if (!(d1 == d2)) {
        CORA_FAIL(Error::wrong_value, std::string("the signals must have the same duration"));
    }
    if (!(!I.is_empty_object())) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must not be empty"));
    }
    priv_check_value(low, "low");
    priv_check_value(up, "up");
}


// Steps -------------------------------------------------------------------------------------------

/// The bounds of ((L & R) - [p, q]) & L, none if an intersection is empty beyond the tolerance eps.
std::optional<std::pair<double, double>> aux_piece(double eps, double p, double q,
                                                   const StlInterval &L, const StlInterval &R) {
    // L & R
    const double lb = std::max(L.lower(), R.lower()), ub = std::min(L.upper(), R.upper());
    if (!(lb - ub <= eps)) {
        return std::nullopt;
    }
    // (L & R) - [p, q], then & L
    const double lb2 = std::max(std::min(lb, ub) - q, L.lower());
    const double ub2 = std::min(std::max(lb, ub) - p, L.upper());
    if (!(lb2 - ub2 <= eps)) {
        return std::nullopt;
    }
    return std::make_pair(std::min(lb2, ub2), std::max(lb2, ub2));
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
FiniteSignal<V> FiniteSignal<V>::until(const StlInterval &I, const FiniteSignal &rhs, V low,
                                       V up) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I, duration(), rhs.duration(), low, up);
    }

    // 1. no witness yet: low everywhere
    FiniteSignal sig({duration()}, {low});
    // 2. the runs of values at least up in both signals
    const auto at_least_up = [up](V v) { return v >= up; };
    const std::vector<StlInterval> lint = find_intervals(at_least_up),
                                   rint = rhs.find_intervals(at_least_up);
    // 3. up on the piece of every pair of runs that has a length
    for (const StlInterval &L : lint) {
        for (const StlInterval &R : rint) {
            const auto piece = aux_piece(machine_eps(), I.lower(), I.upper(), L, R);
            if (piece && piece->first < piece->second) {
                sig = sig.or_(indicator(duration(), StlInterval(piece->first, piece->second), up));
            }
        }
    }
    // 4. with the delay 0 the right-hand side is its own witness, whatever this signal is
    if (I.lower() <= 0) {
        sig = combine([up](V s, V r) { return r >= up ? std::max(s, up) : s; }, sig, rhs);
    }
    // 5. the until
    return sig;
}

template FiniteSignal<bool> FiniteSignal<bool>::until(const StlInterval &,
                                                      const FiniteSignal<bool> &, bool, bool) const;
template FiniteSignal<Kleene> FiniteSignal<Kleene>::until(const StlInterval &,
                                                          const FiniteSignal<Kleene> &, Kleene,
                                                          Kleene) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
