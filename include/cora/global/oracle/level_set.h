// level_set - lean::level_set_intersect, the intersection of a level set and a polynomial zonotope
//
// Syntax:
//           auto r = lean::level_set_intersect(in);
//
// Inputs:
//           in - the set (point, its center and generators, f there), the tolerance, the box
//             contracted to the level set (none: empty) and f's derivatives at its center
//
// Outputs:
//           r - none if empty, else the box or the polynomial zonotope (c, G, GI, E) that
//             CORALean's float definition computes at nearest
//
// See also: lean/request.h, sets/level_set/intersect.cpp

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <optional>
#include <utility>
#include <vector>

namespace cora::lean {

/// The inputs of levelSet.intersect: the values of the level set's function given.
struct LevelSetIntersectIn {
    /// Whether the set is a single point (all generators summed onto the center).
    bool point = false;
    /// The set's center (n).
    cora::Tensor c0;
    /// The set's dependent generators (h, n).
    cora::Tensor gens;
    /// f at the point, when the set is one.
    double g = 0;
    /// The tolerance of the comparison with zero.
    double tol = 0;
    /// The box contracted to the level set, none if empty.
    std::optional<std::pair<cora::Tensor, cora::Tensor>> box;
    /// f at the center of the box.
    double f = 0;
    /// The gradient of f at the center of the box (n).
    cora::Tensor grad;
    /// The Hessian of f at the center of the box (n, n).
    cora::Tensor hess;
    /// The lower bounds of the third derivatives over the box (n * n, n).
    cora::Tensor third_lo;
    /// The upper bounds of the third derivatives over the box (n * n, n).
    cora::Tensor third_hi;
};

/// The result: empty, the box, or the polynomial zonotope.
struct LevelSetIntersectOut {
    /// Whether the intersection is empty.
    bool empty = false;
    /// Whether the result is the box lo, hi.
    bool is_box = false;
    /// The box's lower bounds (n).
    cora::Tensor lo;
    /// The box's upper bounds (n).
    cora::Tensor hi;
    /// The polynomial zonotope's center (n).
    cora::Tensor c;
    /// Its dependent generators (h, n).
    cora::Tensor G;
    /// Its independent generators (q, n).
    cora::Tensor GI;
    /// Its exponent matrix, row by row.
    std::vector<std::vector<int>> E;
};

/// levelSet.intersect (nearest only): CORA.cpp's LevelSet::intersect from the given values.
LevelSetIntersectOut level_set_intersect(const LevelSetIntersectIn &in);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
