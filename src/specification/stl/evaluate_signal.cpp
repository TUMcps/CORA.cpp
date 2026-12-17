// evaluate_signal - the signal of a formula on the signals of its propositions
//
// The formula, desugared (true, false, propositions, ~, &, | and until only; a comparison counts
// as the proposition named by its text), is evaluated on the signals of its propositions, all cut
// to the shortest of their durations (at least dur + maximum_time(), what the formula reads, so the
// value at that time is the one of the cell that starts there): the connectives act at every time,
// and phi1 U[I] phi2 is the until of the signals. On Kleene signals the until is
// unknown where a witness exists only if unknown counts as true, true where one exists with true
// values alone, and false elsewhere (the join of the two untils with up = unknown and up = true).
// The result is cut to [0, dur]. Raises Error::wrong_value for a negative dur, a signal shorter
// than dur + maximum_time() or a proposition without a signal, and Error::not_supported for a
// formula that is not desugared.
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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/evaluateSignal.m
// CORALean: Specification/FiniteSignal/Operations/Until.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <algorithm>
#include <concepts>
#include <map>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

template <TruthValue V>
using Signals = std::map<std::string, FiniteSignal<V>>;

/// The until of two signals: Boolean, or for Kleene values the join of its two refinements.
template <TruthValue V>
FiniteSignal<V> aux_until(const FiniteSignal<V> &l, const StlInterval &I,
                          const FiniteSignal<V> &r) {
    if constexpr (std::same_as<V, bool>) {
        return l.until(I, r);
    } else {
        return l.until(I, r, Kleene::false_, Kleene::unknown) |
               l.until(I, r, Kleene::false_, Kleene::true_);
    }
}

/// The signal of the formula on [0, dur], where the inputs are read.
template <TruthValue V>
FiniteSignal<V> aux_inner(const Stl &phi, double dur, const Signals<V> &signals) {
    switch (phi.kind()) {
    case StlKind::true_:
        return FiniteSignal<V>({dur}, {true_value<V>()});
    case StlKind::false_:
        return FiniteSignal<V>({dur}, {false_value<V>()});
    case StlKind::proposition:
    case StlKind::comparison:
        return signals.at(phi.to_string()).cutoff(dur);
    case StlKind::not_:
        return ~aux_inner(phi.lhs(), dur, signals);
    case StlKind::and_:
        return aux_inner(phi.lhs(), dur, signals) & aux_inner(phi.rhs(), dur, signals);
    case StlKind::or_:
        return aux_inner(phi.lhs(), dur, signals) | aux_inner(phi.rhs(), dur, signals);
    default:
        return aux_until(aux_inner(phi.lhs(), dur, signals), phi.interval(),
                         aux_inner(phi.rhs(), dur, signals));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// The duration of the evaluation: the shortest signal, else what the formula reads.
template <TruthValue V>
double aux_duration(const Stl &phi, double dur, const Signals<V> &signals) {
    double d = signals.empty() ? dur + phi.maximum_time() : signals.begin()->second.duration();
    for (const auto &[name, s] : signals) {
        d = std::min(d, s.duration());
    }
    return d;
}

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

    // 1. evaluated on the signals as long as all of them, cut to [0, dur]
    return aux_inner(*this, aux_duration(*this, dur, signals), signals).cutoff(dur);
}

// The Boolean form: the same evaluation on Boolean signals.
FiniteSignal<bool>
Stl::evaluate_signal(double dur, const std::map<std::string, FiniteSignal<bool>> &signals) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dur, signals);
    }

    // 1. evaluated on the signals as long as all of them, cut to [0, dur]
    return aux_inner(*this, aux_duration(*this, dur, signals), signals).cutoff(dur);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
