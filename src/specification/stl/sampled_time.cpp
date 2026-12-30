// sampled_time - the formula in sampled time: next and windows of one step
//
// The formula of continuous time becomes one of sampled time with step dt (Roehm et al. [1],
// Sec. 4.2): it is put into negation normal form (unless given so), its windows are counted in
// steps of dt (priv_scale_time; bounds between multiples shrink for until and finally, grow for
// release and globally), and the rules of [1, Lemma 4 and Table 1] rewrite every until, release,
// finally and globally into next by whole steps and finally and globally over [0, 1], the windows
// whose formula is checked on the set over one step. The paper's windows of one step are open, the
// ones here are closed: a release from one step on drops the disjunct that would look at the time 1
// (CORA keeps it, and its result then holds of traces that violate the formula). A predicate (an
// identified part, see eval_predicates) that the tables decide becomes true or false, and true and
// false are removed at the end (eliminate_true_false). Raises Error::wrong_value for a dt that is
// not positive and finite.
//
// Syntax:
//           psi = phi.sampled_time(dt);
//           psi = phi.sampled_time(dt, nnf);
//           psi = phi.sampled_time(dt, nnf, time_int);
//           psi = phi.sampled_time(dt, nnf, time_int, time_point);
//
// Inputs:
//           phi - a formula
//           dt - the time step, positive and finite
//           nnf - whether phi is in negation normal form already; optional, default: compute it
//           time_int - the value of each identified part over each step; optional, default: none
//           time_point - the value of each part at each step time; optional, default: none
//
// Outputs:
//           psi - the formula in sampled time, its windows in steps
//
// See also: stl2rtl, consistent_time_step, eval_predicates
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/sampledTime.m
// CORALean: Specification/STL/Operations/TreeSampledTimeFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/stl/private/priv_scale_time.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Predicate Tables --------------------------------------------------------------------------------

/// The tables of the predicates, from the step the formula is read at; none if not given.
struct Pred {
    PredicateTable time_int, time_point;
};

/// The window [0, 1] of one step.
StlInterval aux_step() { return {0.0, 1.0}; }

/// Whether a release from step a may look at the time 1: with closed windows that time is too late
/// for a = 1, where the release itself starts, so the rules leave that disjunct out.
bool aux_past_step(double a) { return a > 1; }


// The Rewriting -----------------------------------------------------------------------------------

/// The rules of the rewriting, which call each other: the members of one struct.
struct Rewriter {
    // the rules of Table 1

    /// phi1 U[a, b] phi2: [1, Lemma 4] for [0, 0], [1, Table 1] rules 2 (a = 0) and 1 (a > 0).
    static Stl aux_until(const Stl &phi, const std::optional<Pred> &pred) {
        const Stl p1 = phi.lhs(), p2 = phi.rhs();
        if (phi.from() == 0 && phi.to() == 0) {
            return aux_rewrite(p2, pred);
        }
        if (phi.from() == 0) {
            const Stl later = p1.until(p2, StlInterval(0.0, phi.to() - 1)).next(1);
            return aux_rewrite(
                p2 | (p1 & p1.globally(aux_step()) & (p2.finally(aux_step()) | later)), pred);
        }
        const Stl later = p1.until(p2, StlInterval(phi.from() - 1, phi.to() - 1)).next(1);
        return aux_rewrite(p1 & p1.globally(aux_step()) & later, pred);
    }

    /// phi1 R[a, b] phi2: [1, Lemma 4] for [0, 0], [1, Table 1] rules 4 (a = 0) and 3 (a > 0).
    static Stl aux_release(const Stl &phi, const std::optional<Pred> &pred) {
        const Stl p1 = phi.lhs(), p2 = phi.rhs();
        if (phi.from() == 0 && phi.to() == 0) {
            return aux_rewrite(p2, pred);
        }
        if (phi.from() == 0) {
            const Stl later = p1.release(p2, StlInterval(0.0, phi.to() - 1)).next(1);
            return aux_rewrite(
                p2 & (p1 | (p2.globally(aux_step()) & (p1.finally(aux_step()) | later))), pred);
        }
        const Stl later = p1.release(p2, StlInterval(phi.from() - 1, phi.to() - 1)).next(1);
        const Stl first = aux_past_step(phi.from()) ? p1 | p1.finally(aux_step()) : p1;
        return aux_rewrite(first | later, pred);
    }

    /// The window of the operand of an until or release one step shorter: [0, b-1] or [a-1, b-1].
    static StlInterval aux_shorter(const Stl &op) {
        return {std::max(op.from() - 1, 0.0), op.to() - 1};
    }

    /// F[0, 1] of an until or a release: [1, Table 1] rules 10, 9, 14 and 13.
    static Stl aux_finally_of(const Stl &psi, const std::optional<Pred> &pred) {
        const Stl p1 = psi.lhs(), p2 = psi.rhs();
        const bool zero = psi.from() == 0;
        if (psi.kind() == StlKind::until) {
            const Stl rest =
                p1 & p1.globally(aux_step()) & p1.until(p2, aux_shorter(psi)).finally(aux_step());
            return aux_rewrite(zero ? p2.finally(aux_step()) |
                                          (p1.globally(aux_step()) & (p2 | rest).next(1))
                                    : p1.globally(aux_step()) & rest.next(1),
                               pred);
        }
        const Stl rel = p1.release(p2, aux_shorter(psi)).finally(aux_step());
        if (zero) {
            return aux_rewrite((p1 & p2).finally(aux_step()) |
                                   (p2.globally(aux_step()) &
                                    (p2 & (p1 | (p2.globally(aux_step()) & rel))).next(1)),
                               pred);
        }
        const Stl first = aux_past_step(psi.from()) ? p1 | p1.finally(aux_step()) : p1;
        return aux_rewrite(p1.finally(aux_step()) | (first | rel).next(1), pred);
    }

    /// G[0, 1] of an until or a release: [1, Table 1] rules 12, 11, 16 and 15.
    static Stl aux_globally_of(const Stl &psi, const std::optional<Pred> &pred) {
        const Stl p1 = psi.lhs(), p2 = psi.rhs();
        const bool zero = psi.from() == 0;
        if (psi.kind() == StlKind::until) {
            const Stl rest =
                p1 & p1.globally(aux_step()) & p1.until(p2, aux_shorter(psi)).globally(aux_step());
            return aux_rewrite(zero ? p2.globally(aux_step()) |
                                          (p1.globally(aux_step()) & (p2 | rest).next(1))
                                    : p1.globally(aux_step()) & rest.next(1),
                               pred);
        }
        const Stl rel = p1.release(p2, aux_shorter(psi)).globally(aux_step());
        if (zero) {
            return aux_rewrite(p2.globally(aux_step()) &
                                   (p1.globally(aux_step()) |
                                    (p2 & (p1 | (p2.globally(aux_step()) & rel))).next(1)),
                               pred);
        }
        const Stl later = aux_past_step(psi.from()) ? p1 | rel : rel;
        return aux_rewrite(p1.globally(aux_step()) | later.next(1), pred);
    }

    /// Whether an operand is an until or a release over [a, b] with b > 0, under a window [0, 1].
    static bool aux_binary_under_step(const Stl &phi) {
        const Stl l = phi.lhs();
        return (l.kind() == StlKind::until || l.kind() == StlKind::release) && l.to() > 0 &&
               phi.from() == 0 && phi.to() == 1;
    }

    /// Whether the operand is a finally or a globally over [0, 1] under a window [0, 1].
    static bool aux_nested_step(const Stl &phi, StlKind kind) {
        const Stl l = phi.lhs();
        return l.kind() == kind && l.from() == 0 && l.to() == 1 && phi.from() == 0 && phi.to() == 1;
    }

    /// F[a, b] phi: [1, Lemma 4] rule 3 and [1, Table 1] rules 7, 8, 9, 10, 13, 14.
    static Stl aux_finally(const Stl &phi, const std::optional<Pred> &pred) {
        const Stl l = phi.lhs();
        const bool step = phi.from() == 0 && phi.to() == 1;
        if (l.kind() == StlKind::next) {
            return aux_rewrite(l.lhs().finally(phi.interval()).next(l.from()), pred);
        }
        if (l.temporal() && step && l.kind() == StlKind::and_) {
            return aux_rewrite((l.lhs().globally(aux_step()) & l.rhs().finally(aux_step())) |
                                   (l.lhs().finally(aux_step()) & l.rhs().globally(aux_step())),
                               pred);
        }
        if (l.temporal() && step && l.kind() == StlKind::or_) {
            return aux_rewrite(l.lhs().finally(aux_step()) | l.rhs().finally(aux_step()), pred);
        }
        if (aux_binary_under_step(phi)) {
            return aux_finally_of(l, pred);
        }
        // a window other than [0, 1]: as an until
        if (!step) {
            return aux_rewrite(Stl(true).until(l, phi.interval()), pred);
        }
        if (aux_nested_step(phi, StlKind::finally)) {
            return aux_rewrite(Stl(true).until(l.lhs(), l.interval()).finally(phi.interval()),
                               pred);
        }
        if (aux_nested_step(phi, StlKind::globally)) {
            return aux_rewrite(Stl(false).release(l.lhs(), l.interval()).finally(phi.interval()),
                               pred);
        }
        return l.temporal() ? aux_rewrite(aux_rewrite(l, pred).finally(phi.interval()), pred) : phi;
    }

    /// G[a, b] phi: [1, Lemma 4] rule 4 and [1, Table 1] rules 5, 6, 11, 12, 15, 16.
    static Stl aux_globally(const Stl &phi, const std::optional<Pred> &pred) {
        const Stl l = phi.lhs();
        const bool step = phi.from() == 0 && phi.to() == 1;
        if (l.kind() == StlKind::next) {
            return aux_rewrite(l.lhs().globally(phi.interval()).next(l.from()), pred);
        }
        if (l.temporal() && step && l.kind() == StlKind::and_) {
            return aux_rewrite(l.lhs().globally(aux_step()) & l.rhs().globally(aux_step()), pred);
        }
        if (l.temporal() && step && l.kind() == StlKind::or_) {
            return aux_rewrite(l.lhs().globally(aux_step()) | l.rhs().globally(aux_step()), pred);
        }
        if (aux_binary_under_step(phi)) {
            return aux_globally_of(l, pred);
        }
        // a window other than [0, 1]: as a release
        if (!step) {
            return aux_rewrite(Stl(false).release(l, phi.interval()), pred);
        }
        if (aux_nested_step(phi, StlKind::globally)) {
            return aux_rewrite(Stl(false).release(l.lhs(), l.interval()).globally(phi.interval()),
                               pred);
        }
        if (aux_nested_step(phi, StlKind::finally)) {
            return aux_rewrite(Stl(true).until(l.lhs(), l.interval()).globally(phi.interval()),
                               pred);
        }
        return l.temporal() ? aux_rewrite(aux_rewrite(l, pred).globally(phi.interval()), pred)
                            : phi;
    }


    // the connectives and next

    /// The tables read a steps later: their first a columns dropped.
    static std::optional<Pred> aux_shift(const std::optional<Pred> &pred, double a) {
        if (!pred) {
            return pred;
        }
        Pred out = *pred;
        for (PredicateTable *T : {&out.time_int, &out.time_point}) {
            for (auto &row : *T) {
                row.erase(row.begin(),
                          row.begin() + std::min<std::ptrdiff_t>(std::llround(a), std::ssize(row)));
            }
        }
        return out;
    }

    /// X[a] phi: the operand rewritten a steps later; a decided operand is its value.
    static Stl aux_next(const Stl &phi, const std::optional<Pred> &pred) {
        const Stl inner = aux_rewrite(phi.lhs(), aux_shift(pred, phi.from()));
        const bool constant = inner.kind() == StlKind::true_ || inner.kind() == StlKind::false_;
        return constant ? inner : inner.next(phi.from());
    }

    /// & and |: an operand that decides the result ends the rewriting.
    static Stl aux_connective(const Stl &phi, const std::optional<Pred> &pred) {
        const bool conj = phi.kind() == StlKind::and_;
        const StlKind absorbing = conj ? StlKind::false_ : StlKind::true_;
        const Stl l = aux_rewrite(phi.lhs(), pred);
        if (l.kind() == absorbing) {
            return Stl(!conj);
        }
        const Stl r = aux_rewrite(phi.rhs(), pred);
        if (r.kind() == absorbing) {
            return Stl(!conj);
        }
        // a neutral operand drops out
        const StlKind neutral = conj ? StlKind::true_ : StlKind::false_;
        if (l.kind() == neutral || r.kind() == neutral) {
            return l.kind() == neutral ? r : l;
        }
        return conj ? l & r : l | r;
    }

    /// The rewriting of [1, Lemma 4 and Table 1], after the decided predicates are replaced.
    static Stl aux_rewrite(const Stl &phi, const std::optional<Pred> &pred) {
        // a predicate the tables decide becomes true or false
        const bool decidable =
            !phi.temporal() ||
            ((phi.kind() == StlKind::finally || phi.kind() == StlKind::globally) &&
             !phi.lhs().temporal());
        const Stl f =
            pred && decidable ? phi.eval_predicates(pred->time_int, pred->time_point) : phi;
        // no temporal operator left: done; else the rule of the operator
        if (!f.temporal()) {
            return f;
        }
        switch (f.kind()) {
        case StlKind::until:
            return aux_until(f, pred);
        case StlKind::release:
            return aux_release(f, pred);
        case StlKind::finally:
            return aux_finally(f, pred);
        case StlKind::globally:
            return aux_globally(f, pred);
        case StlKind::next:
            return aux_next(f, pred);
        default:
            return aux_connective(f, pred);
        }
    }
};


// Checks ------------------------------------------------------------------------------------------

/// Raises if the time step is not positive and finite.
void aux_check_inputs(double dt) {
    if (!(dt > 0 && std::isfinite(dt))) {
        CORA_FAIL(Error::wrong_value,
                  "the time step must be positive and finite, got " + std::to_string(dt));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::sampled_time(double dt, StlNnf nnf, const PredicateTable &time_int,
                      const PredicateTable &time_point) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dt);
    }

    // 1. the tables, if any
    const std::optional<Pred> pred = time_int.empty() && time_point.empty()
                                         ? std::nullopt
                                         : std::optional<Pred>(Pred{time_int, time_point});
    // 2. negation normal form, as [1, Lemma 4] needs
    const Stl phi = nnf == StlNnf::compute ? negation_normal_form() : *this;
    // 3. the windows counted in steps
    const Stl scaled = priv_scale_time(phi, dt, 1.0);
    // 4. the rules of [1, Lemma 4 and Table 1], then true and false removed
    return Rewriter::aux_rewrite(scaled, pred).eliminate_true_false();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
