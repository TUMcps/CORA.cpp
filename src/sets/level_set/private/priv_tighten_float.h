// priv_tighten_float - one constraint of CORALean's LevelSet.tightenDomainFloat, at nearest
//
// The value 0 of f is pushed back from the root over the range of each node: the ranges are read over
// the box, each operand is narrowed by the node's inverse, the two of a binary node one after the
// other on the box the first left. A tree that is not certified defined on the box cuts nothing; a
// negative power, tan off (-pi/2, pi/2) and exp or log of a node whose range exceeds 2^19 pass
// nothing down. The cut box may be empty in a coordinate (lo > hi) where no point satisfies f = 0.
//
// Syntax:
//           std::optional<std::vector<Iv>> cut = priv_tighten_float(f, box);
//
// Inputs:
//           f - the tree of the constraint f(x) = 0
//           box - one finite interval per state
//
// Outputs:
//           cut - the cut box; none where the constraint has no solution in the box
//
// See also: global/expr/private/priv_dyn_expr.h, tighten_domain.cpp, intersect.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORALean: HybridDynamics/Operations/LevelSetTightenDomain.lean
// CORA.cpp: coracpp/levelSet/functions

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_dyn_expr.h"

#include <optional>
#include <vector>

namespace cora::sets {

/// The box cut to the points where the tree can be 0, none where there is no such point.
std::optional<std::vector<tensor::Iv>> priv_tighten_float(const tensor::DynExpr &f,
                                                          const std::vector<tensor::Iv> &box);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
