// test_lean_block_ops - the sets of a partitioned state against the oracle's zonotope operations
//
// priv_decompose, priv_recompose, priv_block_mtimes (matrix and interval matrix), priv_block_plus,
// priv_block_enclose and priv_block_origin (priv_block.cpp) against the oracle's project, cartProd,
// mtimes, mtimesInterval, plus, origin and encloseCut (Zonotope::enclose in its generator order),
// called in CORA.cpp's order (block_mtimes.m: the own block first, then the others in order). Bit
// for bit at nearest, on seeded zonotopes of unequal generator counts, matrices and interval
// matrices, for one block and for partitions into blocks of unequal sizes.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/linearSys/block_ops

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dimensions of a block.
std::vector<int64_t> aux_dims(const std::array<int64_t, 2> &block) {
    std::vector<int64_t> dims;
    for (int64_t d = block[0]; d <= block[1]; ++d) {
        dims.push_back(d);
    }
    return dims;
}

/// The entries of M in the rows of block i and the columns of block j.
Tensor aux_sub(const Tensor &M, const Blocks &blocks, std::size_t i, std::size_t j) {
    return M.slice(-2, blocks[i][0], blocks[i][1] + 1).slice(-1, blocks[j][0], blocks[j][1] + 1);
}

/// The oracle's block product: per block i, the sum over j of M(i, j) Xb_j, own block first.
template <class Map>
std::vector<lean::Zonotope> aux_mtimes(const Blocks &blocks, const std::vector<lean::Zonotope> &Xb,
                                       const Map &map) {
    std::vector<lean::Zonotope> out;
    out.reserve(blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::optional<lean::Zonotope> sum;
        for (std::size_t k = 0; k < blocks.size(); ++k) {
            const std::size_t j = k == 0 ? i : (k <= i ? k - 1 : k);
            lean::Zonotope term = map(Xb[j], i, j);
            sum = sum ? sum->plus(term) : term;
        }
        out.push_back(*sum);
    }
    return out;
}

/// Every block of CORA.cpp agrees with the oracle's.
void aux_check(const std::string &what, const std::vector<Zonotope> &mine,
               const std::vector<lean::Zonotope> &theirs) {
    test::check(mine.size() == theirs.size(), what + ": as many blocks as the oracle");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        const std::string block = what + " block " + std::to_string(i);
        test::check(oracle::agree(block, mine[i], theirs[i]), block + ": exactly the oracle's");
    }
}

/// The block operations on two zonotopes of dimension n, partitioned into `blocks`.
void aux_compare(oracle::Random &rnd, int64_t n, const Blocks &blocks, const std::string &at) {
    const Zonotope X = rnd.zonotope(n, 3), Y = rnd.zonotope(n, 2);
    // 1. the decomposition, as the oracle's projections
    const std::vector<Zonotope> Xb = priv_decompose(X, blocks), Yb = priv_decompose(Y, blocks);
    std::vector<lean::Zonotope> LXb, LYb;
    for (const std::array<int64_t, 2> &block : blocks) {
        LXb.push_back(blocks.size() == 1 ? lean::Zonotope(X)
                                         : lean::Zonotope(X).project(aux_dims(block)));
        LYb.push_back(blocks.size() == 1 ? lean::Zonotope(Y)
                                         : lean::Zonotope(Y).project(aux_dims(block)));
    }
    aux_check("decompose" + at, Xb, LXb);
    // 2. the recomposition, the oracle's products in order
    lean::Zonotope whole = LXb.front();
    for (std::size_t i = 1; i < LXb.size(); ++i) {
        whole = whole.cart_prod(LXb[i]);
    }
    test::check(oracle::agree("recompose" + at, priv_recompose(Xb), whole),
                "recompose" + at + ": exactly the oracle's");
    // 3. the block products with a matrix and an interval matrix
    const Tensor M = rnd.matrix(n, n);
    const Interval IM = rnd.box_matrix(n, n);
    aux_check("mtimes" + at, priv_block_mtimes(M, blocks, Xb),
              aux_mtimes(blocks, LXb, [&](const lean::Zonotope &Z, std::size_t i, std::size_t j) {
                  return Z.linear_map(aux_sub(M, blocks, i, j));
              }));
    aux_check("mtimes interval" + at, priv_block_mtimes(IM, blocks, Xb),
              aux_mtimes(blocks, LXb, [&](const lean::Zonotope &Z, std::size_t i, std::size_t j) {
                  return Z.linear_map(lean::Interval(Interval::matrix(
                      aux_sub(IM.inf(), blocks, i, j), aux_sub(IM.sup(), blocks, i, j))));
              }));
    // 4. the sums and the enclosures, block by block
    std::vector<lean::Zonotope> sums, hulls, hulls_swapped;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        sums.push_back(LXb[i].plus(LYb[i]));
        hulls.push_back(LXb[i].enclose_cut(LYb[i]));
        hulls_swapped.push_back(LYb[i].enclose_cut(LXb[i]));
    }
    aux_check("plus" + at, priv_block_plus(Xb, Yb), sums);
    aux_check("enclose" + at, priv_block_enclose(Xb, Yb), hulls);
    // the first set with the fewer generators
    aux_check("enclose swapped" + at, priv_block_enclose(Yb, Xb), hulls_swapped);
    // 5. the origins of the blocks
    std::vector<lean::Zonotope> origins;
    for (const std::array<int64_t, 2> &block : blocks) {
        origins.push_back(lean::Zonotope::origin(block[1] - block[0] + 1));
    }
    aux_check("origin" + at, priv_block_origin(X.center(), blocks), origins);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.cartProd", [](oracle::Random &rnd) {
        // one block, then partitions into blocks of unequal sizes
        aux_compare(rnd, 3, priv_one_block(3), " one block");
        aux_compare(rnd, 4, {{0, 1}, {2, 3}}, " 2+2");
        aux_compare(rnd, 5, {{0, 0}, {1, 3}, {4, 4}}, " 1+3+1");
        aux_compare(rnd, 6, {{0, 2}, {3, 3}, {4, 5}}, " 3+1+2");
    });
    return test::finish("lean block ops");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
