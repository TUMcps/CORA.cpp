// stl_expr_variable_names - the variable_names of StlExpr
//
// Syntax:
//           res = S.stl_expr_variable_names();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::vector<std::string>
//
// See also: stl

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"
#include "specification/stl/private/priv_node.h" // IWYU pragma: keep

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// The names below the node, sorted as getVariables sorts them.
std::vector<std::string> StlExpr::variable_names() const {
    // 1. the names below the node
    std::vector<std::string> names;
    // 2. collect the names: a variable names itself
    switch (node_->kind) {
    case StlExprKind::variable:
        names.push_back(node_->name);
        break;
    case StlExprKind::number:
        break;
    case StlExprKind::pow:
        names = left().variable_names();
        break;
    default:
        names = left().variable_names();
        for (auto &name : right().variable_names()) {
            names.push_back(name);
        }
    }
    // 3. sort the names
    stl_sort_names(names);
    // 4. names
    return names;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
