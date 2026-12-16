// enclose_nonzero - the ranges of the expressions that are not the constant 0
//
// As enclose of a list, but an expression that is the constant 0 (typical for the entries of a
// derivative) is skipped, and the others are enclosed in one pass that shares subexpressions.
//
// Syntax:
//           R = Expr::enclose_nonzero(fs, x);
//
// Inputs:
//           fs - a list of expressions
//           x - the interval, one range per variable (...); all of one shape
//
// Outputs:
//           R - one entry per expression of fs: its range (...), or none for the constant 0
//
// See also: enclose, eval_matrix

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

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
