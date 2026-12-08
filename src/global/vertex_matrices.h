// vertex_matrices - the distinct matrices among corner points
//
// Syntax:
//           std::vector<Tensor> V = vertex_matrices(corners, rows, cols);
//
// Inputs:
//           corners - stacked matrices as rows (..., K, rows * cols), each matrix column by column
//           rows - the number of rows of a matrix
//           cols - the number of columns of a matrix
//
// Outputs:
//           V - per batch member the distinct rows in ascending order as matrices (K', rows, cols)
//
// See also: Interval::vertex_matrices, Zonotope::vertex_matrices

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the vertices of the matrix sets share MATLAB's unique and vec2mat

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora {

/// The most coordinates (entries or generators) whose 2^n corners are listed.
inline constexpr int64_t kMaxCornerCoordinates = 20;

std::vector<Tensor> vertex_matrices(const Tensor &corners, int64_t rows, int64_t cols);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
