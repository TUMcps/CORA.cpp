// evaluate_signal - the signal of a formula on the signals of its propositions
//
// The formula, desugared (true, false, propositions, ~, &, | and until only; a comparison counts
// as the proposition named by its text), is evaluated on the signals of its propositions, each as
// long as dur + maximum_time(), what the formula reads. The connectives act at every time, and
// phi1 U[I] phi2 is the half-open until of Stl::until, in Kleene's sense on Kleene signals. The
// signals are evaluated as PointSegmentSignals, which hold a value at a single instant: the until
// is (phi1 & phi1.until(I, phi2)) | phi2, the last part only if I contains 0, with the strict until
// of PointSegmentSignal, whose time shifts are exact. The result is the signal on [0, dur]; an
// instant that differs from what follows it is a cell up to the next double. So it has the value of
// the formula at every double in [0, dur); at dur itself it has the value just before, unless dur
// is 0. Raises Error::wrong_value for a negative dur, a signal shorter than dur + maximum_time() or
// a proposition without a signal, and Error::not_supported for a formula that is not desugared.
//
// Syntax:
//           sig = phi.evaluate_signal(dur, signals);
//           b = phi.evaluate_signal(dur, bool_signals);
//
// Inputs:
//           phi - a desugared formula (desugar)
//           dur - the duration of the result, non-negative
//           signals - the Kleene signal of each proposition by name
//           bool_signals - the Boolean signal of each proposition by name
//
// Outputs:
//           sig - the Kleene signal of phi on [0, dur]
//           b - the Boolean signal of phi on [0, dur]
//
// See also: desugar, combine_atomic_propositions, reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/evaluateSignal.m
// CORALean: Specification/OnlineReachSetAnalyzer/Operations/EvaluateExact.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

template <TruthValue V>
using Signals = std::map<std::string, FiniteSignal<V>>;

// The signals as point-segment signals and back ---------------------------------------------------

/// The signal of the same values on [0, duration]; after it the last value, which nothing reads.
template <TruthValue V>
PointSegmentSignal<V> aux_points(const FiniteSignal<V> &s) {
    std::vector<double> t;
    std::vector<V> v;
    double start = 0;
    for (std::size_t i = 0; i < s.time().size(); start = s.time()[i++]) {
        // an empty first cell holds no time
        if (start < s.time()[i] || i + 1 == s.time().size()) {
            t.push_back(start);
            v.insert(v.end(), 2, s.value()[i]);
        }
    }
    return PointSegmentSignal<V>(std::move(t), std::move(v));
}

/// The cells of the signal on [0, dur]: the values at the doubles below dur, at 0 if dur is 0.
template <TruthValue V>
FiniteSignal<V> aux_cells(const PointSegmentSignal<V> &s, double dur) {
    const std::vector<double> &t = s.time_points();
    std::vector<double> start;
    std::vector<V> value;
    const auto from = [&](double a, V v) {
        if (value.empty() || (a < dur && value.back() != v)) {
            start.push_back(a);
            value.push_back(v);
        }
    };
    for (std::size_t k = 0; k < t.size() && (k == 0 || t[k] < dur); ++k) {
        // the instant, and from the next double on the value after it
        from(t[k], s.values()[2 * k]);
        const double next = std::nextafter(t[k], std::numeric_limits<double>::infinity());
        if (k + 1 == t.size() || next < t[k + 1]) {
            from(next, s.values()[2 * k + 1]);
        }
    }
    start.erase(start.begin());
    start.push_back(dur);
    return FiniteSignal<V>(std::move(start), std::move(value));
}


// The recursion -----------------------------------------------------------------------------------

/// The half-open until of two signals: phi1 on [t, t') and phi2 at t', with t' - t in I.
template <TruthValue V>
PointSegmentSignal<V> aux_until(const PointSegmentSignal<V> &l, const StlInterval &I,
                                const PointSegmentSignal<V> &r) {
    // the window of a formula is read by its bounds
    const StlInterval window(I.lower(), I.upper());
    // a delay above 0: phi1 at t too, where the until of the signals asks it only after t
    const PointSegmentSignal<V> later = l & l.until(window, r);
    // the delay 0: phi2 at t itself
    return window.lower() <= 0 ? later | r : later;
}

/// The signal of the formula, on the signals of its propositions.
template <TruthValue V>
PointSegmentSignal<V> aux_inner(const Stl &phi,
                                const std::map<std::string, PointSegmentSignal<V>> &signals) {
    switch (phi.kind()) {
    case StlKind::true_:
        return PointSegmentSignal<V>::uniform_signal(true_value<V>());
    case StlKind::false_:
        return PointSegmentSignal<V>::uniform_signal(false_value<V>());
    case StlKind::proposition:
    case StlKind::comparison:
        return signals.at(phi.to_string());
    case StlKind::not_:
        return ~aux_inner(phi.lhs(), signals);
    case StlKind::and_:
        return aux_inner(phi.lhs(), signals) & aux_inner(phi.rhs(), signals);
    case StlKind::or_:
        return aux_inner(phi.lhs(), signals) | aux_inner(phi.rhs(), signals);
    default:
        return aux_until(aux_inner(phi.lhs(), signals), phi.interval(),
                         aux_inner(phi.rhs(), signals));
    }
}

/// The signal of the formula on [0, dur].
template <TruthValue V>
FiniteSignal<V> aux_evaluate(const Stl &phi, double dur, const Signals<V> &signals) {
    std::map<std::string, PointSegmentSignal<V>> points;
    for (const auto &[name, s] : signals) {
        points.emplace(name, aux_points(s));
    }
    return aux_cells(aux_inner(phi, points), dur);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a node is not of a desugared formula, or a proposition has no signal.
template <TruthValue V>
void aux_check_formula(const Stl &phi, const Signals<V> &signals) {
    const StlKind k = phi.kind();
    if (!(k != StlKind::release && k != StlKind::finally && k != StlKind::globally &&
          k != StlKind::next)) {
        CORA_FAIL(Error::not_supported, "only desugared formulas are evaluated, got " +
                                            phi.to_string() + "; call desugar first");
    }
    if (!(!(k == StlKind::proposition || k == StlKind::comparison) ||
          signals.contains(phi.to_string()))) {
        CORA_FAIL(Error::wrong_value, "no signal for the proposition " + phi.to_string());
    }
    if (k == StlKind::not_ || k == StlKind::and_ || k == StlKind::or_ || k == StlKind::until) {
        aux_check_formula(phi.lhs(), signals);
    }
    if (k == StlKind::and_ || k == StlKind::or_ || k == StlKind::until) {
        aux_check_formula(phi.rhs(), signals);
    }
}

/// Raises for a negative duration, a short signal or a formula that cannot be evaluated.
template <TruthValue V>
void aux_check_inputs(const Stl &phi, double dur, const Signals<V> &signals) {
    if (!(dur >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the duration must be non-negative, got " + std::to_string(dur));
    }
    for (const auto &[name, s] : signals) {
        if (!(s.duration() >= dur + phi.maximum_time())) {
            CORA_FAIL(Error::wrong_value, "the signal of " + name +
                                              " must be as long as the duration plus the "
                                              "horizon of the formula");
        }
    }
    aux_check_formula(phi, signals);
}

} // namespace


// ===========================================  MAIN  =========================================== //

FiniteSignal<Kleene>
Stl::evaluate_signal(double dur, const std::map<std::string, FiniteSignal<Kleene>> &signals) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dur, signals);
    }

    // 1. evaluated on the signals, the values up to dur
    return aux_evaluate(*this, dur, signals);
}

// The Boolean form: the same evaluation on Boolean signals.
FiniteSignal<bool>
Stl::evaluate_signal(double dur, const std::map<std::string, FiniteSignal<bool>> &signals) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dur, signals);
    }

    // 1. evaluated on the signals, the values up to dur
    return aux_evaluate(*this, dur, signals);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
