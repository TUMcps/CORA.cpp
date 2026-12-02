// level_set - the level_set of PolyLevelSet
//
// Syntax:
//           res = P.level_set();
//
// Inputs:
//           -
//
// Outputs:
//           res - a LevelSet
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of PolyLevelSet, split from poly_level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

LevelSet PolyLevelSet::level_set() const {
    // 1. row i: sum_k A(i, k) prod_j x_j^R[k][j] - b_i
    const std::vector<double> a = A_.data(), b = b_.data();
    // 2. numbers of rows and monomials
    const int64_t m = num_rows(), q = num_monomials();
    // 3. the rows
    std::vector<Expr> rows;
    // 4. one per row
    for (int64_t i = 0; i < m; ++i) {
        Expr f(-b[std::size_t(i)]);
        for (int64_t k = 0; k < q; ++k) {
            Expr mono(a[std::size_t(i * q + k)]);
            for (int64_t j = 0; j < p_; ++j)
                if (const int e = R_[std::size_t(k)][std::size_t(j)]; e > 0)
                    mono = mono * pow(Expr::var(int(j)), e);
            f = f + mono;
        }
        rows.push_back(f);
    }
    // 5. the level set
    return {rows, p_, std::vector<CompOp>(std::size_t(m), CompOp::eq)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
