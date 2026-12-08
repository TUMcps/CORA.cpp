// get_clauses - the conjuncts or the disjuncts of a formula
//
// The formula is split at the connective along its left and right operands, left to right; a
// formula that is not that connective is one clause. Error::wrong_value for another type.
//
// Syntax:
//           list = phi.get_clauses();
//           list = phi.get_clauses(type);
//
// Inputs:
//           phi - a formula
//           type - which connective splits the formula (optional):
//             "cnf"   (default) the conjuncts, split at &
//             "dnf"   the disjuncts, split at |
//
// Outputs:
//           list - the clauses, left to right
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/getClauses.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sub-formulas below the nodes of the kind, left to right (aux_getClausesCNF / DNF).
void aux_split(const Stl &phi, StlKind kind, std::vector<Stl> &list) {
    if (phi.kind() != kind) {
        list.push_back(phi);
        return;
    }
    aux_split(phi.lhs(), kind, list);
    aux_split(phi.rhs(), kind, list);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Stl::get_clauses are wrong.
void aux_check_inputs(const std::string &type) {
    if (!(type == "cnf" || type == "dnf")) {
        CORA_FAIL(Error::wrong_value,
                  std::string("get_clauses: the type must be \"cnf\" or \"dnf\""));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Stl> Stl::get_clauses(const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type);
    }

    // 1. the clauses found
    std::vector<Stl> list;
    // 2. split the formula at the connective
    aux_split(*this, type == "cnf" ? StlKind::and_ : StlKind::or_, list);
    // 3. clauses
    return list;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
