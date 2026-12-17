// get_variables - the variables that occur in a formula
//
// The variables of all comparisons, each once; a variable that is declared but not used is not
// listed.
//
// Syntax:
//           names = phi.get_variables();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           names - the names of the variables, shortest first, then alphabetically
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/getVariables.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names of the variables below the node, with repetitions.
void aux_collect(const Stl &phi, std::vector<std::string> &names) {
    const StlKind k = phi.kind();
    if (k == StlKind::true_ || k == StlKind::false_ || k == StlKind::proposition) {
        return;
    }
    // a comparison names the variables of its sides, the operators those of their operands
    if (k == StlKind::comparison) {
        for (const StlExpr &e : {phi.expr_lhs(), phi.expr_rhs()}) {
            for (auto &name : e.variable_names()) {
                names.push_back(name);
            }
        }
        return;
    }
    aux_collect(phi.lhs(), names);
    const bool unary =
        k == StlKind::not_ || k == StlKind::next || k == StlKind::finally || k == StlKind::globally;
    if (!unary) {
        aux_collect(phi.rhs(), names);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::string> Stl::get_variables() const {
    // check inputs
    InputChecks checks;

    // 1. the names found
    std::vector<std::string> names;
    // 2. collect the variables
    aux_collect(*this, names);
    // 3. sort the names
    stl_sort_names(names);
    // 4. variable names
    return names;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
