// isequal - whether two formulas have the same structure
//
// The kinds agree and the parts agree: comparisons by their operator and sides (StlExpr::isequal),
// the operands of & and | in either order, the windows of the temporal operators by the values of
// their bounds (the openness of the ends and the identifiers are not compared), and the operands as
// formulas.
//
// Syntax:
//           res = phi.isequal(psi);
//           res = (phi == psi);
//           res = (phi != psi);
//
// Inputs:
//           phi - a formula
//           psi - a formula
//
// Outputs:
//           res - whether the two formulas are equal
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"

#include <cmath>
#include <cstdio>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// Same structure; and and or commute, the windows compare by their bounds.
bool Stl::isequal(const Stl &other) const {
    // 1. different kinds differ
    if (kind() != other.kind()) {
        return false;
    }
    // 2. compare by kind
    switch (kind()) {
    case StlKind::true_:
    case StlKind::false_:
        return true;
    case StlKind::comparison:
        return cmp() == other.cmp() && expr_lhs().isequal(other.expr_lhs()) &&
               expr_rhs().isequal(other.expr_rhs());
    case StlKind::and_:
    case StlKind::or_:
        return (lhs().isequal(other.lhs()) && rhs().isequal(other.rhs())) ||
               (lhs().isequal(other.rhs()) && rhs().isequal(other.lhs()));
    // 3. the windows compare by their bounds
    case StlKind::finally:
    case StlKind::globally:
    case StlKind::next:
        return from() == other.from() && to() == other.to() && lhs().isequal(other.lhs());
    case StlKind::until:
    case StlKind::release:
        return from() == other.from() && to() == other.to() && lhs().isequal(other.lhs()) &&
               rhs().isequal(other.rhs());
    case StlKind::not_:
        return lhs().isequal(other.lhs());
    }
    // 4. no such kind
    CORA_FAIL(Error::report_to_dev, "isequal: an unknown formula kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
