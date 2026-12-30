// volume - the volume of a zonotope, exactly or by a bound
//
// "exact" is 2^n times the sum of |det G_S| over the n-subsets S of the generators, taken in
// blocks. "alamo" is 2^n sqrt(det(G G')), a lower bound. "reduce" is the exact volume of the
// zonotope after the order reduction "pca", which contains it: an upper bound with fewer subsets.
//
// Syntax:
//           v = Z.volume();
//           v = Z.volume(method);
//           v = Z.volume("reduce", order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           method - how the volume is computed (optional):
//             "exact" (default)   the sum over the subsets of generators
//             "alamo"             a lower bound
//             "reduce"            an upper bound: the volume after the order reduction pca
//           order - the order of "reduce"; optional, default 5
//
// Outputs:
//           v - the volume (...); 0 if the generators do not span the space (rank below n)
//
// See also: is_full_dim, interval
//
// References:
//    [1] E. Gover, N. Krikorian. "Determinants and the volumes of parallelotopes and zonotopes",
//        Linear Algebra and its Applications 433(1), 2010, pp. 28-40.
//    [2] J. M. Bravo, T. Alamo, E. F. Camacho. "Bounded error identification of systems with
//        time-varying parameters", IEEE TAC 51(7), 2006, pp. 1144-1150.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       03-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/volume_.m
// CORA: matrixSet/@matZonotope/volume.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the rank of G (..., n, m) is below n, as (..., 1, 1): the smallest singular value is at
/// most max(n, m) eps (largest), as MATLAB's rank (n <= m).
Tensor aux_rank_deficient(const Tensor &G) {
    const int64_t n = G.shape()[G.ndim() - 2], m = G.shape().back();
    const Tensor values = G.detach().svd()[1]; // (..., n, 1), descending
    const double scale = double(std::max(n, m)) * machine_eps(G.dtype());
    const Tensor bound = values.slice(-2, 0, 1) * scale;
    return values.slice(-2, n - 1, n).less_equal(bound);
}

/// The sum of |det G_S| over the n-subsets S of the columns of G (..., n, m), as (..., 1, 1), a
/// block of subsets at a time.
Tensor aux_sum_of_determinants(const Tensor &G) {
    const int64_t n = G.shape()[G.ndim() - 2], m = G.shape().back(), batch = G.ndim() - 2;
    const int64_t members = std::max<int64_t>(1, G.numel() / std::max<int64_t>(1, n * m));
    const int64_t block = std::max<int64_t>(1, numerics::kSubsetBlock / (members * n * n));
    Shape shape = G.shape();
    shape[batch] = shape[batch + 1] = 1;
    Tensor sum = G.zeros_like(shape);
    Combinations subsets(m, n);
    for (std::vector<int64_t> flat = subsets.next(block); !flat.empty();
         flat = subsets.next(block)) {
        const int64_t count = int64_t(flat.size()) / n;
        std::vector<double> indices(flat.size());
        std::transform(flat.begin(), flat.end(), indices.begin(),
                       [](int64_t i) { return static_cast<double>(i); });
        const Tensor chosen = Tensor::like(G, indices, {count, n});
        sum = sum + priv_abs_det(priv_column_subsets(G, chosen)).sum(int(batch));
    }
    return sum;
}

/// sqrt(det(G G')) for G (..., n, m) of rank n, as (..., 1, 1), by the Cholesky factor of G G'; the
/// Gram matrices of the members `skip` marks are replaced by the identity.
Tensor aux_gram_volume(const Tensor &G, const Tensor &skip) {
    const Tensor gram = G.matmul(G.matrix_transpose());
    const Tensor safe = Tensor::where(skip, gram.eye_like(gram.shape().back()), gram);
    return safe.cholesky().diagonal().prod(-2, true);
}

/// The zero volume of each member (...): for a zonotope of too few
/// generators.
Tensor aux_zero_volumes(const Tensor &c) {
    Shape shape = c.expand_dims(-1).shape();
    shape[shape.size() - 2] = 1;
    return c.expand_dims(-1).zeros_like(shape);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::volume are wrong.
void aux_check_inputs(const std::string &method, int order, bool batch) {
    if (!(method == "exact" || method == "reduce" || method == "alamo")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact', 'reduce' or 'alamo', got '" + method + "'");
    }
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a positive integer, got " + std::to_string(order));
    }
    if (method == "reduce" && batch) {
        CORA_FAIL(Error::not_supported, "the method 'reduce' takes one zonotope, not a batch");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::volume(const std::string &method, int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order, c_.ndim() > elem_rank_);
        priv_check_range({c_, G_});
    }

    // 1. a matrix zonotope by its stacked matrices; "reduce" exactly after the reduction
    if (elem_rank_ == 2 || method == "reduce") {
        return elem_rank_ == 2 ? stacked().volume(method, order) : reduce_pca(order).volume();
    }
    // 2. dimension, and number of generators
    const int64_t n = dim(), m = nr_generators();
    // 3. the volume of each member (...), computed as (..., 1, 1)
    const Tensor zero = aux_zero_volumes(c_);
    // 4. fewer generators than dimensions: no volume
    if (m < n) {
        return zero.squeeze(-1).squeeze(-1);
    }
    // 5. which members have generators of too low rank
    const Tensor deficient = aux_rank_deficient(G_.matrix_transpose());
    // 6. the exact or the Gram volume, zero if the generators are deficient
    const Tensor value = method == "exact" ? aux_sum_of_determinants(G_.matrix_transpose())
                                           : aux_gram_volume(G_.matrix_transpose(), deficient);
    // 7. 2^n is a power of two: the scaling is exact
    return Tensor::where(deficient, zero, value * std::ldexp(1.0, int(n))).squeeze(-1).squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
