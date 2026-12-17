// desugar - the formula over until and the logic only
//
// The temporal operators are written with until: release as ~(~phi U ~psi), finally as true U phi,
// globally as ~(true U ~phi) and next X[a] as true U[a, a] phi, each with the window of the
// operator. The comparisons, true, false, ~, & and | are kept.
//
//           phi R psi = ~(~phi U ~psi),   F phi = true U phi,   G phi = ~(true U ~phi)
//
// Syntax:
//           res = phi.desugar();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           res - the formula with until, &, |, ~, comparisons and constants only
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/desugar.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The temporal operator as until: phi R psi = ~(~phi U ~psi), F phi = true U phi,
/// G phi = ~(true U ~phi), X[a] phi = true U[a, a] phi.
Stl aux_desugar_temporal(const Stl &phi) {
    switch (phi.kind()) {
    case StlKind::until:
        return phi.lhs().desugar().until(phi.rhs().desugar(), phi.interval());
    case StlKind::release:
        return phi.lhs().desugar().not_().until(phi.rhs().desugar().not_(), phi.interval()).not_();
    case StlKind::finally:
        return Stl(true).until(phi.lhs().desugar(), phi.interval());
    case StlKind::globally:
        return Stl(true).until(phi.lhs().desugar().not_(), phi.interval()).not_();
    case StlKind::next:
        return Stl(true).until(phi.lhs().desugar(), phi.interval());
    default:
        CORA_FAIL(Error::report_to_dev, "unknown formula kind");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::desugar() const {
    // check inputs
    InputChecks checks;

    // 1. the connectives by their operands, the temporal operators as until
    switch (kind()) {
    case StlKind::and_:
        return lhs().desugar().and_(rhs().desugar());
    case StlKind::or_:
        return lhs().desugar().or_(rhs().desugar());
    case StlKind::not_:
        return lhs().desugar().not_();
    case StlKind::true_:
    case StlKind::false_:
    case StlKind::comparison:
    case StlKind::proposition:
        return *this;
    default:
        return aux_desugar_temporal(*this);
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
