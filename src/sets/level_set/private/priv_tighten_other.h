// priv_tighten_other - the contractor of the constraints that CORALean's trees do not cover
//
// See also: priv_tighten_other.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/levelSet/functions

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/expr/private/priv_dyn_expr.h"

#include <optional>
#include <vector>

namespace cora::sets {

/// The box cut to the points where f can be 0, none where there is no such point; in doubles,
/// with no theorem.
std::optional<std::vector<tensor::Iv>> priv_tighten_other(const tensor::Expr &f,
                                                          const std::vector<tensor::Iv> &box);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
