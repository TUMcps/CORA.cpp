// priv_tighten_tree - one constraint of CORALean's SyntaxTree.contractFloat, at nearest
//
// CORA's forward-backward contraction with the inverse and the hyperbolic functions: the ranges of
// the nodes over the box from the leaves up, then the value 0 back from the root, each operand
// narrowed by the inverse of its node. It takes sums, differences, products, negations, natural
// powers, square roots and the elementary functions, each where its theorem holds: exp, log and the
// hyperbolic functions below 2^19, log from 1 on, asin, acos, acosh and atanh inside their domains,
// tan inside (-pi/2, pi/2).
//
// Syntax:
//           std::optional<TreeCut> cut = priv_tighten_tree(f, box);
//
// Inputs:
//           f - the constraint f(x) = 0
//           box - one finite interval per state
//
// Outputs:
//           cut - the cut box, none in it where no point satisfies the constraint; none at all
//           where
//                 an operation is not taken or not certified over the box
//
// See also: priv_tighten_float.h, priv_tighten_other.h, tighten_domain.cpp

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORALean: Specification/SyntaxTree/Operations/ContractFloat.lean
// CORA.cpp: coracpp/levelSet/functions

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/nearest_interval.h"

#include <optional>
#include <vector>

namespace cora::sets {

/// The box that a constraint leaves, none where no point satisfies it.
using TreeCut = std::optional<std::vector<Iv>>;

/// The box cut to the points where f can be 0; none where a node is not certified over the box.
std::optional<TreeCut> priv_tighten_tree(const tensor::Expr &f, const std::vector<Iv> &box);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
