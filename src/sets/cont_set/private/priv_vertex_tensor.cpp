// priv_vertex_tensor - the vertices of the members of a batch as one tensor
//
// A member with fewer vertices than the largest count repeats its last vertex up to that count,
// which leaves the convex hull of its vertices unchanged, so no mask is needed; a member without
// a vertex (an empty member) is rows of NaN. All members empty give p = 0.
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
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's vertices are a matrix of one set; a batch needs a common count
// CORALean: Global/VertexTensor.lean
// CORA.cpp: coracpp/contSet/vertex_tensor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_vertex_tensor.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest number of vertices of a member.
std::size_t aux_largest_count(const std::vector<std::vector<double>> &members, std::size_t n) {
    std::size_t p = 0;
    for (const std::vector<double> &rows : members) {
        p = std::max(p, rows.size() / n);
    }
    return p;
}

/// The rows of every member, each padded to p rows by its last one; an empty member is NaN rows.
std::vector<double> aux_padded(const std::vector<std::vector<double>> &members, std::size_t p,
                               std::size_t n) {
    std::vector<double> data;
    data.reserve(members.size() * p * n);
    for (const std::vector<double> &rows : members) {
        if (rows.empty()) {
            data.insert(data.end(), p * n, std::numeric_limits<double>::quiet_NaN());
            continue;
        }
        data.insert(data.end(), rows.begin(), rows.end());
        // the last vertex again, up to p rows
        for (std::size_t k = rows.size() / n; k < p; ++k) {
            data.insert(data.end(), rows.end() - static_cast<std::ptrdiff_t>(n), rows.end());
        }
    }
    return data;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_vertex_tensor(const std::vector<std::vector<double>> &members, const Tensor &like) {
    // 1. the dimension, the last axis of like
    Shape shape = like.shape();
    const auto n = static_cast<std::size_t>(shape.back());
    // 2. the largest count of a member
    const std::size_t p = aux_largest_count(members, n);
    // 3. the shape (batch..., p, n)
    shape.pop_back();
    shape.push_back(static_cast<int64_t>(p));
    shape.push_back(static_cast<int64_t>(n));
    // 4. the members padded to p rows, like the set's tensors
    return Tensor::like(like, aux_padded(members, p, n), shape);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
