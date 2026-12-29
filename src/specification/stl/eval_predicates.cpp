// eval_predicates - the predicates of a formula that a reachable set decides, made true or false
//
// The identified non-temporal parts of a formula (assign_identifiers: part id) are looked up in
// two tables of a reachable set of uniform steps: time_int(id-1, k) says whether all, none or
// some states of the set over step k satisfy part id, time_point(id-1, k) the same for the set at
// the start of step k. A part read at step k becomes true or false where time_point decides it; a
// next by a steps reads its operand a steps later. G[a, b] of a part is true if the sets over the
// steps a, ..., b-1 all satisfy it, false if one of those or of the time points a, ..., b
// violates it (in this order); F[a, b] is true if one of the time points satisfies it, false if
// all sets over the steps violate it. A
// window [a, a] is true or false as the time point a says. Other operators keep their operands.
// Steps outside a table count as unknown. After a replacement eliminate_true_false simplifies the
// formula. A window that is no whole number of steps raises Error::wrong_value.
//
// Syntax:
//           psi = phi.eval_predicates(time_int);
//           psi = phi.eval_predicates(time_int, time_point);
//
// Inputs:
//           phi - a formula with identified parts and windows in steps (sampled time)
//           time_int - the value of each part over each step (one row per part)
//           time_point - the value of each part at each step time; optional, default: unknown
//
// Outputs:
//           psi - the formula with the decided parts replaced by true or false
//
// See also: assign_identifiers, sampled_time, eliminate_true_false

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/evalPredicates.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Tables --------------------------------------------------------------------------------------

/// The two tables of a reachable set.
struct Tables {
    const PredicateTable &time_int;
    const PredicateTable &time_point;
};

/// The value of part id at step k of a table; unknown outside it.
Kleene aux_at(const PredicateTable &T, int64_t id, int64_t k) {
    const auto row = static_cast<std::size_t>(id - 1);
    if (id < 1 || row >= T.size() || k < 0 || static_cast<std::size_t>(k) >= T[row].size()) {
        return Kleene::unknown;
    }
    return T[row][static_cast<std::size_t>(k)];
}

/// The step count of a window bound, an infinite bound as the largest step.
int64_t aux_steps(double v) {
    return std::isfinite(v) ? std::llround(v) : std::numeric_limits<int32_t>::max();
}

/// The values of part id at the steps first, ..., last of a table (cut to its length).
template <class F>
void aux_each(const PredicateTable &T, int64_t id, int64_t first, int64_t last, F f) {
    const auto row = static_cast<std::size_t>(id - 1);
    const int64_t end = row < T.size() ? static_cast<int64_t>(T[row].size()) - 1 : -1;
    for (int64_t k = first; k <= last && k <= end; ++k) {
        f(T[row][static_cast<std::size_t>(k)]);
    }
}


// The Rewriting -----------------------------------------------------------------------------------

/// G (globally) or F (finally) over a part, read at step `time`: true, false, or unchanged.
Stl aux_window(const Stl &phi, int64_t time, const Tables &t, bool &mod) {
    const int64_t id = phi.lhs().id(), a = time + aux_steps(phi.from());
    const int64_t b = time + aux_steps(phi.to());
    // a window of length 0 holds no step: the operand at its time point decides
    if (a == b) {
        const Kleene v = aux_at(t.time_point, id, a);
        mod = mod || v != Kleene::unknown;
        return v == Kleene::true_ ? Stl(true) : v == Kleene::false_ ? Stl(false) : phi;
    }
    // how many sets over the steps a, ..., b-1 are true or false, and the time points a, ..., b
    int64_t n_true = 0, n_false = 0, p_true = 0, p_false = 0;
    aux_each(t.time_int, id, a, b - 1, [&](Kleene v) {
        n_true += v == Kleene::true_ ? 1 : 0;
        n_false += v == Kleene::false_ ? 1 : 0;
    });
    aux_each(t.time_point, id, a, b, [&](Kleene v) {
        p_true += v == Kleene::true_ ? 1 : 0;
        p_false += v == Kleene::false_ ? 1 : 0;
    });
    // globally: all over the steps; finally: one time point
    const bool globally = phi.kind() == StlKind::globally;
    // all of the steps a, ..., b-1; a step past the table is unknown
    const bool all_true = n_true == b - a, all_false = n_false == b - a;
    const bool holds = globally ? all_true : p_true > 0;
    const bool fails = globally ? n_false + p_false > 0 : all_false;
    mod = mod || holds || fails;
    return holds ? Stl(true) : fails ? Stl(false) : phi;
}

/// Whether a part has an identifier that the tables know.
bool aux_known(const Stl &part, const Tables &t) {
    return part.id() > 0 && static_cast<std::size_t>(part.id()) <= t.time_int.size() &&
           (t.time_point.empty() || static_cast<std::size_t>(part.id()) <= t.time_point.size());
}

/// The formula read at step `time` with the decided parts replaced; mod records a replacement.
Stl aux_recursive(const Stl &phi, int64_t time, const Tables &t, bool &mod) {
    // a part is decided by the time point it is read at
    if (!phi.temporal()) {
        const Kleene v = aux_at(t.time_point, phi.id(), time);
        mod = mod || v != Kleene::unknown;
        return v == Kleene::true_ ? Stl(true) : v == Kleene::false_ ? Stl(false) : phi;
    }
    switch (phi.kind()) {
    case StlKind::next:
        return aux_recursive(phi.lhs(), time + aux_steps(phi.from()), t, mod).next(phi.from());
    case StlKind::globally:
    case StlKind::finally:
        return !phi.lhs().temporal() && aux_known(phi.lhs(), t) ? aux_window(phi, time, t, mod)
                                                                : phi;
    case StlKind::and_:
        return aux_recursive(phi.lhs(), time, t, mod).and_(aux_recursive(phi.rhs(), time, t, mod));
    case StlKind::or_:
        return aux_recursive(phi.lhs(), time, t, mod).or_(aux_recursive(phi.rhs(), time, t, mod));
    default:
        return phi;
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Whether every window of the formula counts whole steps.
bool aux_whole_windows(const Stl &phi) {
    if (!phi.temporal()) {
        return true;
    }
    const bool binary = phi.kind() == StlKind::and_ || phi.kind() == StlKind::or_ ||
                        phi.kind() == StlKind::until || phi.kind() == StlKind::release;
    const bool windowed =
        phi.kind() != StlKind::not_ && phi.kind() != StlKind::and_ && phi.kind() != StlKind::or_;
    const bool whole = !windowed || (phi.from() == std::floor(phi.from()) &&
                                     (std::isinf(phi.to()) || phi.to() == std::floor(phi.to())));
    return whole && aux_whole_windows(phi.lhs()) && (!binary || aux_whole_windows(phi.rhs()));
}

/// Raises if a window of the formula is not counted in whole steps.
void aux_check_inputs(const Stl &phi) {
    if (!aux_whole_windows(phi)) {
        CORA_FAIL(Error::wrong_value,
                  "the windows must count whole steps (sampled_time), got " + phi.to_string());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::eval_predicates(const PredicateTable &time_int, const PredicateTable &time_point) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the parts replaced, from step 0
    bool mod = false;
    const Stl res = aux_recursive(*this, 0, Tables{time_int, time_point}, mod);
    // 2. true and false simplified away where something was replaced
    return mod ? res.eliminate_true_false() : res;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
