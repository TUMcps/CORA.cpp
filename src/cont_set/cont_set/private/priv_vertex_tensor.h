// priv_vertex_tensor - the vertices of the members of a batch as one tensor
//
// Syntax:
//           Tensor V = priv_vertex_tensor(members, like);
//
// Inputs:
//           members - the vertices of each member, row after row, in the order of the batch
//           like - a tensor (batch..., n) of the set's backend and batch shape, as its center
//
// Outputs:
//           V - the vertices (batch..., p, n), p the largest count of a member
//
// See also: ContSet::vertices

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's vertices are a matrix of one set; a batch needs a common count

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {

Tensor priv_vertex_tensor(const std::vector<std::vector<double>> &members, const Tensor &like);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
