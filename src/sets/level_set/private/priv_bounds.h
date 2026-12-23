// priv_bounds - the bounds of the functions of a level set over a box, as computed
//
// Over a finite box, a function of the operations of priv_dyn_expr's trees is evaluated on its
// tree, unbounded where an operation is not certainly defined on the box; other functions and
// unbounded boxes by Expr::enclose. At nearest the two ends of a point's range can cross by an ulp,
// so they are not an Interval.
//
// Syntax:
//           auto [lo, hi] = priv_level_bounds(L.equations(), I);
//           auto [lo, hi] = priv_finite_level_bounds(L.equations(), I);
//
// Inputs:
//           eq - the functions of the constraints
//           I - a single interval
//
// Outputs:
//           lo - the lower bound of each function
//           hi - the upper bound of each function
//
// See also: fun_han.cpp, contains.cpp, is_intersecting.cpp

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of LevelSet
// CORA.cpp: coracpp/levelSet/functions
// CORALean: HybridDynamics/Operations/LevelSetFunHanFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <utility>
#include <vector>

namespace cora::sets {

/// The lower and the upper bounds of the functions over the box I.
std::pair<std::vector<double>, std::vector<double>>
priv_level_bounds(const std::vector<tensor::Expr> &eq, const Interval &I);

/// priv_level_bounds, a NaN bound refused (Error::reach_set_explosion).
std::pair<std::vector<double>, std::vector<double>>
priv_finite_level_bounds(const std::vector<tensor::Expr> &eq, const Interval &I);

/// priv_finite_level_bounds of every point (..., n) as the box with equal ends: count * eq.size()
/// values each, the functions of a point together.
std::pair<std::vector<double>, std::vector<double>>
priv_point_level_bounds(const std::vector<tensor::Expr> &eq, const Tensor &points, int64_t n);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
