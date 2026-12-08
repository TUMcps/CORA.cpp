// assign_identifiers - the formula with its non-temporal parts numbered
//
// The formula is walked left to right; every maximal sub-formula without a temporal operator gets
// an identifier 1, 2, ... (with_id) and is added to the list. The operators around them (~, &, |,
// next, finally, globally, until, release) are rebuilt on the numbered parts.
//
// Syntax:
//           auto [numbered, parts] = phi.assign_identifiers();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           numbered - the formula, each maximal non-temporal sub-formula carrying its id 1, 2, ...
//           parts - those sub-formulas, numbered, in the order of the ids
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/assignIdentifiers.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// aux_recursive: the formula with the ids following those in list; each numbered part is added.
Stl aux_number(const Stl &phi, std::vector<Stl> &list) {
    if (!phi.temporal()) {
        const Stl res = phi.with_id(static_cast<int64_t>(list.size()) + 1);
        list.push_back(res);
        return res;
    }
    const StlKind k = phi.kind();
    if (k == StlKind::next) {
        return aux_number(phi.lhs(), list).next(phi.from());
    }
    if (k == StlKind::globally) {
        return aux_number(phi.lhs(), list).globally(phi.interval());
    }
    if (k == StlKind::finally) {
        return aux_number(phi.lhs(), list).finally(phi.interval());
    }
    if (k == StlKind::not_) {
        return aux_number(phi.lhs(), list).not_();
    }
    // two operands: the left one is numbered first
    const Stl l = aux_number(phi.lhs(), list);
    const Stl r = aux_number(phi.rhs(), list);
    if (k == StlKind::until) {
        return l.until(r, phi.interval());
    }
    if (k == StlKind::release) {
        return l.release(r, phi.interval());
    }
    return k == StlKind::and_ ? l.and_(r) : l.or_(r);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Stl, std::vector<Stl>> Stl::assign_identifiers() const {
    // check inputs
    InputChecks checks;

    // 1. the formulas that are numbered
    std::vector<Stl> list;
    // 2. the formula with numbered nodes
    Stl res = aux_number(*this, list);
    // 3. both
    return {res, list};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
