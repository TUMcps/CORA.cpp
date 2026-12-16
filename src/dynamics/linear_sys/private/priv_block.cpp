// priv_block - sets of a partitioned state: decompose, recompose, products and sums by block
//
// See also: priv_block.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA spreads these over block_mtimes, block_operation, block_zeros and recompose.
// CORA.cpp: coracpp/linearSys/block_ops

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_block.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries of M in the rows and columns of two blocks.
Tensor aux_sub(const Tensor &M, const std::array<int64_t, 2> &rows,
               const std::array<int64_t, 2> &cols) {
    return M.slice(-2, rows[0], rows[1] + 1).slice(-1, cols[0], cols[1] + 1);
}

Interval aux_sub(const Interval &M, const std::array<int64_t, 2> &rows,
                 const std::array<int64_t, 2> &cols) {
    return Interval::matrix(aux_sub(M.inf(), rows, cols), aux_sub(M.sup(), rows, cols));
}

/// The block i of M Xb: the sum over j of M(i, j) Xb_j.
template <class Matrix>
std::vector<Zonotope> aux_mtimes(const Matrix &M, const Blocks &blocks,
                                 const std::vector<Zonotope> &Xb) {
    std::vector<Zonotope> out;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        // the own block comes first, so its generators stay aligned with those of Xb_i (enclose)
        std::optional<Zonotope> sum;
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            const std::size_t j = k == 0 ? i : (k <= i ? k - 1 : k);
            Zonotope term = Xb[j].linear_map(aux_sub(M, blocks[i], blocks[j]));
            sum = sum ? sum->plus(term) : std::move(term);
        }
        out.push_back(std::move(*sum));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Blocks priv_one_block(int64_t n) {
    // 1. the one block that spans the whole state
    return {{0, n - 1}};
}

std::vector<Zonotope> priv_decompose(const Zonotope &X, const Blocks &blocks) {
    // 1. one block that spans the state is the set itself
    if (blocks.size() == 1) {
        return {X};
    }
    // 2. the parts, one per block
    std::vector<Zonotope> parts;
    // 3. every part of the decomposition as a zonotope
    for (const Set &S : X.decompose(blocks)) {
        parts.push_back(S.as<Zonotope>());
    }
    // 4. the parts
    return parts;
}

Zonotope priv_recompose(const std::vector<Zonotope> &Xb) {
    // 1. the first block
    Zonotope X = Xb.front();
    // 2. the Cartesian product with every further block
    for (std::size_t i = 1; i < Xb.size(); ++i) {
        X = X.cart_prod(Xb[i]);
    }
    // 3. the set of the whole state
    return X;
}

// the same product for a matrix and for an interval matrix
std::vector<Zonotope> priv_block_mtimes(const Tensor &M, const Blocks &blocks,
                                        const std::vector<Zonotope> &Xb) {
    // 1. the product with a matrix, block by block
    return aux_mtimes(M, blocks, Xb);
}

std::vector<Zonotope> priv_block_mtimes(const Interval &M, const Blocks &blocks,
                                        const std::vector<Zonotope> &Xb) {
    // 1. the product with an interval matrix, block by block
    return aux_mtimes(M, blocks, Xb);
}

// the Minkowski sums and the enclosures act on the blocks one by one
std::vector<Zonotope> priv_block_plus(const std::vector<Zonotope> &Xb,
                                      const std::vector<Zonotope> &Yb) {
    // 1. the sums of the blocks, with room for all of them
    std::vector<Zonotope> out;
    out.reserve(Xb.size());
    // 2. the Minkowski sum of block i of both
    for (std::size_t i = 0; i < Xb.size(); ++i) {
        out.push_back(Xb[i].plus(Yb[i]));
    }
    // 3. the sums
    return out;
}

// the enclosure of the blocks Xb and Yb, block by block
std::vector<Zonotope> priv_block_enclose(const std::vector<Zonotope> &Xb,
                                         const std::vector<Zonotope> &Yb) {
    // 1. the enclosures of the blocks, with room for all of them
    std::vector<Zonotope> out;
    out.reserve(Xb.size());
    // 2. the enclosure of block i of both
    for (std::size_t i = 0; i < Xb.size(); ++i) {
        out.push_back(Xb[i].enclose(Yb[i]));
    }
    // 3. the enclosures
    return out;
}

std::vector<Zonotope> priv_block_origin(const Tensor &like, const Blocks &blocks) {
    // 1. the origins of the blocks
    std::vector<Zonotope> out;
    // 2. the origin of every block: its center zero and no generator
    for (const std::array<int64_t, 2> &block : blocks) {
        const int64_t n = block[1] - block[0] + 1;
        out.emplace_back(like.zeros_like({n}), like.zeros_like({0, n}));
    }
    // 3. the origins
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
