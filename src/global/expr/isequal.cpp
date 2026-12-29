// isequal - whether two lists of expressions describe the same functions
//
// The lists have one length and each pair is proved to be the same function up to the tolerance
// (same_function): multiplied out or node by node the same expression, its numbers off by at most
// tol, absolutely or relative to the smaller one. No proof is no equality.
//
// Syntax:
//           bool res = tensor::isequal(f, g, tol);
//
// Inputs:
//           f - expressions of the variables
//           g - expressions of the same variables
//           tol - the tolerance of the numbers in the expressions, absolute or relative; 0: the
//             same functions
//
// Outputs:
//           res - whether the two lists are equal
//
// See also: same_function, NonlinearSys::isequal, LevelSet::isequal

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB compares symbolic expressions with simplify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/expr/same_function.h"

#include <cstddef>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

bool isequal(const std::vector<Expr> &f, const std::vector<Expr> &g, double tol) {
    // 1. one function per component
    if (f.size() != g.size()) {
        return false;
    }
    // 2. every pair
    for (std::size_t i = 0; i < f.size(); ++i) {
        if (!same_function(f[i], g[i], tol)) {
            return false;
        }
    }
    // 3. all pairs agree
    return true;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
