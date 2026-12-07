// stl_expr_variables - the variables of StlExpr
//
// Syntax:
//           res = StlExpr::stl_expr_variables(name, n);
//
// Inputs:
//           name - a std::string
//           n - a int64_t
//
// Outputs:
//           res - a std::vector<StlExpr>
//
// See also: stl

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Stl, split from stl.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlExpr::variables are wrong.
void aux_check_inputs(const std::string &name, int64_t n) {
    if (!(!name.empty() && n >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("stl: the name must be non-empty and n at least 1"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The variables name1, ..., namen, numbered from 1 as CORA names them.
std::vector<StlExpr> StlExpr::variables(const std::string &name, int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(name, n);
    }

    // 1. the variables
    std::vector<StlExpr> out;
    // 2. room for n
    out.reserve(static_cast<std::size_t>(n));
    // 3. number them from 1
    for (int64_t i = 0; i < n; ++i) {
        out.push_back(variable(name + std::to_string(i + 1), i));
    }
    // 4. variables
    return out;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
