// isequal - the isequal of Stl
//
// Syntax:
//           res = S.isequal(other);
//
// Inputs:
//           other - a Stl
//
// Outputs:
//           res - a bool
//
// See also: stl

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// Same structure; and and or commute, the windows compare by their bounds (CORA's isequal).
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
    // 3. no such kind
    // the windows compare by their bounds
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
    CORA_FAIL(Error::report_to_dev, "isequal: an unknown formula kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
