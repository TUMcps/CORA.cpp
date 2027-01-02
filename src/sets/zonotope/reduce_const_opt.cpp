// reduce_const_opt - order reduction by a parallelotope of small volume, optimized row by row
//
// The generators of the smallest Girard metric are enclosed by the parallelotope of n generators
// C that has a small |det C| among those around them [1, Sec. III.D]; the others stay. With B =
// C^-1 that is: maximize |det B| such that ||G' b_i||_1 <= 1 for every row b_i of B. The
// determinant is linear in one row, so each row is optimized by a linear program in turn, from the
// principal axes on, until the volume no longer shrinks. The result is a local optimum. C is then
// scaled so that it holds the generators, whatever the programs answered.
//
// Syntax:
//           Zred = Z.reduce_const_opt();
//           Zred = Z.reduce_const_opt(order);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z; Z itself if it has few enough generators. The
//             reduced generators must span the space (Error::not_supported)
//
// Guarantee: outer
//
// See also: reduce, reduce_pca, reduce_sadraddini
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceConstOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most sweeps over the rows.
constexpr int kMaxSweeps = 20;

/// Raises if the inputs of Zonotope::reduce_const_opt are wrong.
void aux_check_inputs(const Tensor &c, const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(c.ndim() == 1 && G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

/// The product of row i of B (n x n, row-major) with the column i of `inverse`.
double aux_product(const std::vector<double> &b, const std::vector<double> &inverse, int64_t i) {
    const int64_t n = int64_t(b.size());
    double sum = 0;
    for (int64_t k = 0; k < n; ++k) {
        sum += b[std::size_t(k)] * inverse[std::size_t(k * n + i)];
    }
    return sum;
}

/// One sweep over the rows of B = C^-1, each replaced by the best one: the dual of the norm of the
/// column of C for the generators. The relative growth of |det B|; B stays where none grows it.
double aux_sweep(std::vector<double> &B, const HostZonotope &G, const Tensor &like) {
    const int64_t n = G.n;
    double growth = 1;
    for (int64_t i = 0; i < n; ++i) {
        const std::vector<double> C = Tensor::like(like, B, {n, n}).inv().data();
        std::vector<double> column(static_cast<std::size_t>(n));
        for (int64_t k = 0; k < n; ++k) {
            column[std::size_t(k)] = C[std::size_t(k * n + i)];
        }
        std::vector<double> y = priv_zonotope_norm_minimizer(G, column).normal;
        if (int64_t(y.size()) != n) {
            continue;
        }
        // the row must keep the generators in the strip |b' x| <= 1
        double length = 0;
        for (int64_t j = 0; j < G.m; ++j) {
            double along = 0;
            for (int64_t k = 0; k < n; ++k) {
                along += y[std::size_t(k)] * G.G[std::size_t(k * G.m + j)];
            }
            length += std::abs(along);
        }
        for (double &x : y) {
            x /= length;
        }
        const double gain = std::abs(aux_product(y, C, i));
        if (std::isfinite(gain) && gain > 1) {
            std::copy(y.begin(), y.end(), B.begin() + std::ptrdiff_t(i * n));
            growth *= gain;
        }
    }
    return growth - 1;
}

/// The n generators (columns, n x n) of a small parallelotope around the generators Gr (rows,
/// (m, n)), which span the space.
Tensor aux_parallelotope(const Tensor &Gr) {
    const int64_t n = Gr.size(-1), m = Gr.size(-2);
    // the principal axes, every row of their inverse scaled to the generators
    const Tensor U = Gr.matrix_transpose().matmul(Gr).svd()[0];
    const Tensor widths = Gr.matmul(U).abs().sum(-2);
    std::vector<double> B = U.matrix_transpose().divide(widths.expand_dims(-1)).data();
    const HostZonotope G{n, m, std::vector<double>(std::size_t(n), 0.0),
                         Gr.matrix_transpose().data()};
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        if (aux_sweep(B, G, Gr) <= numerics::kVolumeGain) {
            break;
        }
    }
    const Tensor C = Tensor::like(Gr, B, {n, n}).inv();
    // each generator of C as long as the generators need it
    const Tensor reach = C.solve(Gr.matrix_transpose()).abs().sum(-1);
    return C.multiply(reach.expand_dims(0));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_const_opt(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, G_, order);
    }

    // 1. the generators that stay and those that are reduced
    const auto [kept, reduced] = priv_picked_generators(G_, order);
    // 2. nothing to reduce
    if (reduced.size(0) == 0) {
        return *this;
    }
    // 3. no parallelotope of finite size holds generators of a subspace more tightly
    if (reduced.matrix_rank() < dim()) {
        CORA_FAIL(Error::not_supported, "'constOpt' needs reduced generators that span the space; "
                                        "use 'pca' or 'girard'");
    }
    // 4. the products of the rows must neither overflow nor vanish
    priv_check_products(reduced);
    // 5. the kept generators and the parallelotope around the others, as rows
    return priv_copied_ids(
        {c_, Tensor::concat({kept, aux_parallelotope(reduced).matrix_transpose()}, -2)}, *this,
        kept.shape()[0]);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
