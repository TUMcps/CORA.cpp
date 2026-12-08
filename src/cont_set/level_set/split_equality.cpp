// split_equality - the equality part and the inequality part of a level set
//
// The first level set holds the '==' constraints, the second the others, each in its order. A part
// without constraints is none.
//
// Syntax:
//           [eq, ineq] = L.split_equality();
//
// Inputs:
//           L - a level set
//
// Outputs:
//           eq - the level set of the '==' constraints; none if there is none
//           ineq - the level set of the '<=' and '<' constraints; none if there is none
//
// See also: complement

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/splitEquality.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/level_set/level_set.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The constraints with the comparison eq (or all others) and their comparisons.
std::pair<std::vector<Expr>, std::vector<CompOp>>
aux_constraints(const std::vector<Expr> &constraints, const std::vector<CompOp> &ops,
                bool equalities) {
    std::vector<Expr> part;
    std::vector<CompOp> part_ops;
    for (std::size_t i = 0; i < constraints.size(); ++i) {
        if ((ops[i] == CompOp::eq) == equalities) {
            part.push_back(constraints[i]);
            part_ops.push_back(ops[i]);
        }
    }
    return {part, part_ops};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<std::optional<LevelSet>, std::optional<LevelSet>> LevelSet::split_equality() const {
    // check inputs
    InputChecks checks;

    // 1. the equalities and their comparisons
    const auto [eq_part, eq_ops] = aux_constraints(eq_, ops_, true);
    // 2. the inequalities and their comparisons
    const auto [ineq_part, ineq_ops] = aux_constraints(eq_, ops_, false);
    // 3. the parts
    std::pair<std::optional<LevelSet>, std::optional<LevelSet>> out;
    // 4. the equalities
    if (!eq_part.empty()) {
        out.first.emplace(eq_part, dim(), eq_ops);
    }
    // 5. the inequalities
    if (!ineq_part.empty()) {
        out.second.emplace(ineq_part, dim(), ineq_ops);
    }
    // 6. both parts
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
