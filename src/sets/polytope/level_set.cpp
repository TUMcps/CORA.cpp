// level_set - the level set of a polytope
//
// One constraint f_i(x) = a_i' x - b_i <= 0 per inequality row, then two per equality row (Ae x -
// be and be - Ae x), symbolic in the states. CORA refuses equality rows. A vertex form is turned
// into rows (constraints). Not a batch.
//
// Syntax:
//           LevelSet ls = P.level_set();
//
// Inputs:
//           P - a polytope of dimension n with at least one row, not a batch
//
// Outputs:
//           ls - the same set; a polytope without rows is Error::not_supported
//
// Guarantee: exact
//
// See also: constraints, Ellipsoid::level_set

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl
// CORA: contSet/@polytope/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Adds the functions sign (a_i' x - b_i) of the rows of A (m, n) and b (m) to eq.
void aux_add_rows(std::vector<tensor::Expr> &eq, const Tensor &A, const Tensor &b, double sign) {
    const std::size_t m = std::size_t(A.shape()[0]), n = std::size_t(A.shape()[1]);
    const std::vector<double> a = A.data(), c = b.data();
    for (std::size_t i = 0; i < m; ++i) {
        tensor::Expr f(-sign * c[i]);
        for (std::size_t j = 0; j < n; ++j) {
            f = f + tensor::Expr::var(int(j)) * (sign * a[i * n + j]);
        }
        eq.push_back(f);
    }
}

/// The functions of the inequalities, then of each equality from both sides.
std::vector<tensor::Expr> aux_functions(const Polytope::Constraints &H) {
    std::vector<tensor::Expr> eq;
    aux_add_rows(eq, H.A, H.b, 1.0);
    aux_add_rows(eq, H.Ae, H.be, 1.0);
    aux_add_rows(eq, H.Ae, H.be, -1.0);
    return eq;
}

/// Raises if the rows of the polytope are a batch or there is none.
void aux_check_rows(const Tensor &A, const Tensor &Ae) {
    if (A.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "it supports a single polytope, not a batch");
    }
    if (A.shape()[0] + Ae.shape()[0] == 0) {
        CORA_FAIL(Error::not_supported, "a polytope without rows has no level set");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet Polytope::level_set() const {
    // check inputs
    InputChecks checks;

    // 1. the rows, computed from the vertices if only they are held
    const Constraints H = constraints();
    aux_check_rows(H.A, H.Ae);
    // 2. their functions, each compared with <= 0
    const std::vector<tensor::Expr> eq = aux_functions(H);
    const std::vector<CompOp> ops(eq.size(), CompOp::le);
    // 3. the set
    return {eq, dim(), ops};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
