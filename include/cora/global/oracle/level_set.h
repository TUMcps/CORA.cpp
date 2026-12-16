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
    bool point = false;
    /// The set's center (n) and dependent generators (h, n), and f at its point.
    cora::Tensor c0, gens;
    double g = 0, tol = 0;
    /// The box contracted to the level set, none if empty.
    std::optional<std::pair<cora::Tensor, cora::Tensor>> box;
    /// f, its gradient (n) and Hessian (n, n) at the center; the third derivatives (n * n, n).
    double f = 0;
    cora::Tensor grad, hess, third_lo, third_hi;
};

/// The result: empty, the box, or the polynomial zonotope.
struct LevelSetIntersectOut {
    bool empty = false, is_box = false;
    cora::Tensor lo, hi, c, G, GI;
    std::vector<std::vector<int>> E;
};

/// levelSet.intersect (nearest only): CORA.cpp's LevelSet::intersect from the given values.
LevelSetIntersectOut level_set_intersect(const LevelSetIntersectIn &in);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
