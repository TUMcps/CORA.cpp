// enclose_nonzero - the enclose_nonzero of Expr
//
// Syntax:
//           res = Expr::enclose_nonzero(exprs, x);
//
// Inputs:
//           exprs - a std::vector<Expr>
//           x - a std::vector<Range>
//
// Outputs:
//           res - a std::vector<std::optional<Range>>
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// The zero entries are skipped: most entries of a typical derivative.
std::vector<std::optional<Range>> Expr::enclose_nonzero(const std::vector<Expr> &exprs,
                                                        const std::vector<Range> &x) {
    // 1. the expressions that are not zero
    std::vector<Expr> nonzero;
    // 2. the nonzero ones
    for (const Expr &e : exprs) {
        if (!e.is_zero()) {
            nonzero.push_back(e);
        }
    }
    // 3. their enclosures
    const std::vector<Range> ranges = Expr::enclose(nonzero, x);
    // 4. an enclosure per expression, none for a zero
    std::vector<std::optional<Range>> out;
    // 5. room for them
    out.reserve(exprs.size());
    // 6. the next nonzero enclosure
    std::size_t next = 0;
    // 7. each expression
    for (const Expr &e : exprs) {
        out.push_back(e.is_zero() ? std::nullopt : std::optional<Range>(ranges[next++]));
    }
    // 8. result
    return out;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
