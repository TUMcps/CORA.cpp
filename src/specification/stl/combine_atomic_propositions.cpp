// combine_atomic_propositions - the comparisons of a formula replaced by atomic propositions
//
// Every comparison of the formula becomes the atomic proposition of its set (convert2set: a
// polytope for a linear comparison, else a level set), named by the text of the comparison; the
// propositions already in the formula keep theirs. The result is the formula over propositions
// only and the propositions by name, which the analyzers of reachable sets read (ReachSetAnalyzer).
// Equal comparisons share one name and one proposition.
//
// Syntax:
//           [psi, aps] = phi.combine_atomic_propositions();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           psi - the formula with every comparison replaced by a proposition
//           aps - the propositions of psi by name
//
// See also: convert2set, masks, evaluate_signal, reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/combineAtomicPropositions.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/stl.h"
#include "specification/stl/private/priv_temporal.h"

#include <map>
#include <string>
#include <utility>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Props = std::map<std::string, AtomicProposition>;

/// The formula with its comparisons replaced, the propositions collected in aps.
Stl aux_inner(const Stl &phi, Props &aps) {
    switch (phi.kind()) {
    case StlKind::proposition:
        aps.insert_or_assign(phi.name(), phi.atomic_proposition());
        return phi;
    // a comparison becomes the proposition of its set, named by its text
    case StlKind::comparison: {
        const AtomicProposition ap(phi.convert2set());
        aps.insert_or_assign(phi.to_string(), ap);
        return Stl::proposition(phi.to_string(), ap);
    }
    case StlKind::not_:
        return aux_inner(phi.lhs(), aps).not_();
    case StlKind::and_:
        return aux_inner(phi.lhs(), aps).and_(aux_inner(phi.rhs(), aps));
    case StlKind::or_:
        return aux_inner(phi.lhs(), aps).or_(aux_inner(phi.rhs(), aps));
    // the temporal operators keep their windows
    case StlKind::until:
    case StlKind::release: {
        const Stl l = aux_inner(phi.lhs(), aps), r = aux_inner(phi.rhs(), aps);
        return priv_temporal(phi.kind(), l, &r, phi.interval());
    }
    case StlKind::finally:
    case StlKind::globally:
    case StlKind::next:
        return priv_temporal(phi.kind(), aux_inner(phi.lhs(), aps), nullptr, phi.interval());
    default:
        return phi;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Stl, std::map<std::string, AtomicProposition>> Stl::combine_atomic_propositions() const {
    // check inputs
    InputChecks checks;

    // 1. the formula over propositions, collecting them
    Props aps;
    const Stl psi = aux_inner(*this, aps);
    // 2. the formula and its propositions
    return {psi, aps};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
