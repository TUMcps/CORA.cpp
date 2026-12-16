// negation_normal_form - the formula with negations only at the comparisons
//
// ~ is pushed to the leaves by the duals: & and | swap, finally and globally swap, until and
// release swap, next stays, true and false swap, and a negated comparison becomes the comparison
// that fails (< to >=, <= to >, > to <=, >= to <), with its sides unchanged.
//
//           ~(phi U psi) = ~phi R ~psi,   ~F phi = G ~phi
//
// Syntax:
//           res = phi.negation_normal_form();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           res - the formula without ~
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/negationNormalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// aux_recursive(obj, neg): the formula, negated if neg, in negation normal form. A negated
/// comparison becomes the one that fails (docs/cora-differences.md).
Stl aux_push(const Stl &phi, bool neg) {
    const auto both = [&](StlKind k, const Stl &a, const Stl &b) {
        return k == StlKind::and_ ? a.and_(b) : a.or_(b);
    };
    switch (phi.kind()) {
    case StlKind::and_:
        return both(neg ? StlKind::or_ : StlKind::and_, aux_push(phi.lhs(), neg),
                    aux_push(phi.rhs(), neg));
    case StlKind::or_:
        return both(neg ? StlKind::and_ : StlKind::or_, aux_push(phi.lhs(), neg),
                    aux_push(phi.rhs(), neg));
    case StlKind::not_:
        return aux_push(phi.lhs(), !neg);
    // the temporal operators swap with their duals under a negation
    case StlKind::finally:
        return neg ? aux_push(phi.lhs(), true).globally(phi.interval())
                   : aux_push(phi.lhs(), false).finally(phi.interval());
    case StlKind::globally:
        return neg ? aux_push(phi.lhs(), true).finally(phi.interval())
                   : aux_push(phi.lhs(), false).globally(phi.interval());
    // until and release are duals of each other
    case StlKind::until:
        return neg ? aux_push(phi.lhs(), true).release(aux_push(phi.rhs(), true), phi.interval())
                   : aux_push(phi.lhs(), false).until(aux_push(phi.rhs(), false), phi.interval());
    case StlKind::release:
        return neg ? aux_push(phi.lhs(), true).until(aux_push(phi.rhs(), true), phi.interval())
                   : aux_push(phi.lhs(), false).release(aux_push(phi.rhs(), false), phi.interval());
    case StlKind::next:
        return aux_push(phi.lhs(), neg).next(phi.from());
    case StlKind::comparison:
        return neg ? Stl::compare(stl_cmp_negate(phi.cmp()), phi.expr_lhs(), phi.expr_rhs()) : phi;
    // a proposition has no negated form: the negation stays on it
    case StlKind::proposition:
        return neg ? phi.not_() : phi;
    case StlKind::true_:
        return Stl(!neg);
    case StlKind::false_:
        return Stl(neg);
    }
    CORA_FAIL(Error::report_to_dev, "unknown formula kind");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::negation_normal_form() const {
    // check inputs
    InputChecks checks;

    // 1. negations pushed to the predicates
    return aux_push(*this, false);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
