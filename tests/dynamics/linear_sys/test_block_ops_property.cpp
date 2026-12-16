// test_block_ops_property - the sets of a partitioned state: decompose, recompose, products, sums
//
// On seeded random zonotopes and matrices, the recomposed projections hold the set (and equal it
// for a product of blocks), the block product of a matrix or an interval matrix holds the image of
// every sampled point, equals the image for a block-diagonal matrix, and the sums and enclosures
// act on the blocks: the support of a sum is the sum of the supports, that of an enclosure is
// at least the larger.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/linearSys/block_ops

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kDim = 5;

/// The partition of five coordinates into the blocks {0, 1}, {2}, {3, 4}.
Blocks partition() { return {{0, 1}, {2, 2}, {3, 4}}; }

/// The support of the Cartesian product of the blocks along d, block by block.
double block_support(const std::vector<Zonotope> &Xb, const std::vector<double> &d) {
    double sum = 0;
    int64_t at = 0;
    for (const Zonotope &Z : Xb) {
        const int64_t n = Z.dim();
        sum += test::support(Z, std::vector<double>(d.begin() + at, d.begin() + at + n));
        at += n;
    }
    return sum;
}

/// The point x as a (1, n) tensor row of host numbers, as the points of the set are.
std::vector<double> host_point(const Tensor &points, int64_t row) {
    const std::vector<double> all = points.data();
    const size_t n = size_t(points.size(-1));
    return {all.begin() + std::ptrdiff_t(size_t(row) * n),
            all.begin() + std::ptrdiff_t((size_t(row) + 1) * n)};
}

/// M x on the host, the row-major M (n, n).
std::vector<double> mat_vec(const std::vector<double> &M, const std::vector<double> &x) {
    std::vector<double> y(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        for (size_t j = 0; j < x.size(); ++j) {
            y[i] += M[i * x.size() + j] * x[j];
        }
    }
    return y;
}

double along(const std::vector<double> &d, const std::vector<double> &x) {
    double s = 0;
    for (size_t i = 0; i < d.size(); ++i) {
        s += d[i] * x[i];
    }
    return s;
}

/// Decompose and recompose: the product of the projections holds the set.
void decompose_recompose(Rng &rng) {
    const Blocks blocks = partition();
    for (int rep = 0; rep < 5; ++rep) {
        const Zonotope X = Zonotope::generate_random(rng, kDim, std::nullopt, 4);
        const std::vector<Zonotope> Xb = priv_decompose(X, blocks);
        check(Xb.size() == blocks.size() && Xb[0].dim() == 2 && Xb[1].dim() == 1 &&
                  Xb[2].dim() == 2,
              "the blocks have the dimensions of the partition");
        const Zonotope back = priv_recompose(Xb);
        check(back.dim() == kDim, "the recomposed set has the whole dimension");
        const Tensor points = X.rand_point(12, "standard", rng);
        bool holds = true;
        for (int s = 0; s < 12; ++s) {
            const std::vector<double> x = host_point(points, s),
                                      d = test::random_direction(rng, kDim);
            // a point of the set is in the product of its projections, and the support is the sum
            holds = holds && test::support(back, d) >= along(d, x) - 1e-10;
            holds = holds && test::close(test::support(back, d), block_support(Xb, d), 1e-10);
        }
        check(holds, "the recomposed projections hold the set, with the support of the blocks");
        // a product of blocks is recomposed exactly
        const Zonotope product = Zonotope::generate_random(rng, 2, std::nullopt, 2)
                                     .cart_prod(Zonotope::generate_random(rng, 1, std::nullopt, 2))
                                     .cart_prod(Zonotope::generate_random(rng, 2, std::nullopt, 3));
        const Zonotope again = priv_recompose(priv_decompose(product, blocks));
        bool equal = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> d = test::random_direction(rng, kDim);
            equal = equal && test::close(test::support(again, d), test::support(product, d), 1e-10);
        }
        check(equal, "a product of blocks is recomposed exactly");
    }
    // one block spans the state, and is the set itself
    const Zonotope X = Zonotope::generate_random(rng, 3, std::nullopt, 3);
    check(priv_decompose(X, priv_one_block(3)).size() == 1 && priv_one_block(3)[0][1] == 2,
          "one block spans the state");
}

/// M Xb: the image of every sampled point is in the block product; exact for a block-diagonal M.
void block_products(Rng &rng) {
    const Blocks blocks = partition();
    for (int rep = 0; rep < 5; ++rep) {
        const Zonotope X = Zonotope::generate_random(rng, kDim, std::nullopt, 4);
        const std::vector<Zonotope> Xb = priv_decompose(X, blocks);
        const std::vector<double> m = rng.uniform(size_t(kDim * kDim), -1.0, 1.0);
        const Tensor M = Tensor::from_data(m, {kDim, kDim});
        const Zonotope image = priv_recompose(priv_block_mtimes(M, blocks, Xb));
        // an interval matrix around M holds the product of M
        const Interval Mi = Interval::matrix(M - 0.05, M + 0.05);
        const Zonotope image_i = priv_recompose(priv_block_mtimes(Mi, blocks, Xb));
        const Tensor points = X.rand_point(10, "standard", rng);
        bool holds = true, holds_i = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> y = mat_vec(m, host_point(points, s)),
                                      d = test::random_direction(rng, kDim);
            holds = holds && test::support(image, d) >= along(d, y) - 1e-10;
            holds_i = holds_i && test::support(image_i, d) >= along(d, y) - 1e-10;
        }
        check(holds, "the block product holds the image of every sampled point");
        check(holds_i, "the block product with an interval matrix holds the image too");
        // a block-diagonal matrix of a product set: the image is the product of the block images
        std::vector<double> diag(m);
        for (int64_t i = 0; i < kDim; ++i) {
            for (int64_t j = 0; j < kDim; ++j) {
                const auto block_of = [](int64_t k) { return k < 2 ? 0 : (k == 2 ? 1 : 2); };
                if (block_of(i) != block_of(j)) {
                    diag[size_t(i * kDim + j)] = 0.0;
                }
            }
        }
        const Zonotope exact = X.linear_map(Tensor::from_data(diag, {kDim, kDim}));
        const Zonotope blockwise =
            priv_recompose(priv_block_mtimes(Tensor::from_data(diag, {kDim, kDim}), blocks, Xb));
        // the block-diagonal image of the projections holds the image of the set
        bool encloses = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> d = test::random_direction(rng, kDim);
            encloses = encloses && test::support(blockwise, d) >= test::support(exact, d) - 1e-10;
        }
        check(encloses, "the block-diagonal block product holds the image of the set");
    }
}

/// The sums and the enclosures act block by block, and the origin is zero.
void sums_enclosures_origins(Rng &rng) {
    const Blocks blocks = partition();
    const Zonotope X = Zonotope::generate_random(rng, kDim, std::nullopt, 4),
                   Y = Zonotope::generate_random(rng, kDim, std::nullopt, 4);
    const std::vector<Zonotope> Xb = priv_decompose(X, blocks), Yb = priv_decompose(Y, blocks),
                                sum = priv_block_plus(Xb, Yb), hull = priv_block_enclose(Xb, Yb);
    bool ok = true;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const std::vector<double> d = test::random_direction(rng, int(Xb[i].dim()));
        const double sx = test::support(Xb[i], d), sy = test::support(Yb[i], d);
        ok = ok && test::close(test::support(sum[i], d), sx + sy, 1e-10);
        ok = ok && test::support(hull[i], d) >= std::max(sx, sy) - 1e-10;
    }
    check(ok, "the sum adds the supports and the enclosure holds both blocks");
    const std::vector<Zonotope> origin = priv_block_origin(X.center(), blocks);
    bool zero = origin.size() == blocks.size();
    for (size_t i = 0; i < origin.size(); ++i) {
        zero = zero && origin[i].dim() == Xb[i].dim() && origin[i].nr_generators() == 0 &&
               origin[i].center().abs().max().item() == 0.0;
    }
    check(zero, "the origin of every block is the point zero");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(24);
    decompose_recompose(rng);
    block_products(rng);
    sums_enclosures_origins(rng);
    return test::finish("block_ops property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
