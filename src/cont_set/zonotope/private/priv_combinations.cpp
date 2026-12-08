// priv_combinations - the n-subsets of {0, ..., total - 1}, and the matrices they pick from G
//
// Syntax:
//           Combinations subsets(total, n);
//           flat = subsets.next(count);
//           Tensor P = priv_column_subsets(G, members);
//           Tensor d = priv_abs_det(P);
//
// Inputs:
//           total - the number of indices
//           n - the size of a subset
//           count - how many subsets to produce
//           G - the columns (..., r, m)
//           members - the column indices (B, n), one subset per row
//
// Outputs:
//           flat - up to `count` subsets in lexicographic order as one flat list (empty when done)
//           P - the columns G(:, members(b, :)) (..., B, r, n)
//           d - the absolute determinants (..., 1, 1) of the matrices P (..., n, n)
//
// See also: dominant_directions, volume

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's batchCombinator and its determinants, shared by volume and
//                dominant_directions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Moves `current` to the next n-subset of {0, ..., total - 1} in lexicographic order: the last
/// index that has room is raised, those after it restart. False if there is no next one.
bool aux_successor(std::vector<int64_t> &current, int64_t total, int64_t n) {
    int64_t i = n - 1;
    while (i >= 0 && current[i] == total - n + i) {
        --i;
    }
    if (i < 0) {
        return false;
    }
    ++current[i];
    for (int64_t j = i + 1; j < n; ++j) {
        current[j] = current[j - 1] + 1;
    }
    return true;
}

/// The shape (..., r, B, n) of the picked columns, grouped by subset, for G (..., r, m).
Shape aux_picked_shape(const Tensor &G, int64_t B, int64_t n) {
    const int64_t batch = G.ndim() - 2;
    Shape shape;
    for (int64_t i = 0; i < batch; ++i) {
        shape.push_back(G.shape()[i]);
    }
    shape.push_back(G.shape()[batch]);
    shape.push_back(B);
    shape.push_back(n);
    return shape;
}

/// The axes that exchange r and B in (..., r, B, n), after `batch` batch axes.
std::vector<int> aux_exchange_axes(int64_t batch) {
    std::vector<int> axes(batch + 3);
    for (int64_t i = 0; i < batch; ++i) {
        axes[i] = int(i);
    }
    axes[batch] = int(batch) + 1;
    axes[batch + 1] = int(batch);
    axes[batch + 2] = int(batch) + 2;
    return axes;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Combinations::Combinations(int64_t total, int64_t n) : total_(total), n_(n), current_(n) {
    // 1. the first subset is {0, ..., n - 1}
    for (int64_t i = 0; i < n; ++i) {
        current_[i] = i;
    }
    // 2. there is none if n exceeds the total, or is below one
    done_ = n > total || n < 1;
}

std::vector<int64_t> Combinations::next(int64_t count) {
    // 1. the flat list of subsets
    std::vector<int64_t> flat;
    // 2. up to `count` subsets, each followed by its successor
    for (int64_t produced = 0; produced < count && !done_; ++produced) {
        flat.insert(flat.end(), current_.begin(), current_.end());
        if (!aux_successor(current_, total_, n_)) {
            done_ = true;
            break;
        }
    }
    // 3. the subsets
    return flat;
}

Tensor priv_column_subsets(const Tensor &G, const Tensor &members) {
    // 1. the number B of subsets, the size n of a subset, and the number of batch axes
    const int64_t B = members.shape()[0], n = members.shape()[1], batch = G.ndim() - 2;
    // 2. the shape (..., r, B, n) of the picked columns, grouped by subset
    const Shape shape = aux_picked_shape(G, B, n);
    // 3. the axes that exchange r and B
    const std::vector<int> axes = aux_exchange_axes(batch);
    // 4. (..., r, B * n) -> (..., r, B, n) -> (..., B, r, n)
    return G.take(members.reshape({B * n}), -1).reshape(shape).permute_dims(axes);
}

Tensor priv_abs_det(const Tensor &P) { return P.qr().second.diagonal().prod(-2, true); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
