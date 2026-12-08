// generate_random - a random ellipsoid
//
// The shape matrix is Q = A'A for a Gaussian A (n, n). Its singular values below sqrt(tol) of the
// largest are lifted, one to three of them are set to 0 for a degenerate ellipsoid, and Q is scaled
// to entries below 10. The center is N(0, 1)^n.
//
// Syntax:
//           E = Ellipsoid::generate_random(rng);
//           E = Ellipsoid::generate_random(rng, dimension);
//           E = Ellipsoid::generate_random(rng, dimension, center);
//           E = Ellipsoid::generate_random(rng, dimension, center, is_degenerate);
//
// Inputs:
//           rng - the generator of the random numbers
//           dimension - dimension n >= 1; optional, default: the length of center, else uniform in
//             1..30
//           center - center (n); optional, default: N(0, 1)^n
//           is_degenerate - whether Q is singular; optional, default false
//
// Outputs:
//           E - the random ellipsoid
//
// See also: Zonotope::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Draws -------------------------------------------------------------------------------------------

/// The largest dimension of a random ellipsoid.
constexpr int64_t kMaxDimension = 30;

/// A matrix (rows, cols) of standard normal draws.
CORA_FROM_NUMBERS Tensor aux_draw(Rng &rng, int64_t rows, int64_t cols) {
    std::vector<double> values(static_cast<std::size_t>(rows * cols));
    rng.normal(values.data(), values.size(), 1.0);
    return Tensor::from_data(values, {rows, cols});
}

/// Zeroes randi(n) of the singular values s, at randi(n) positions drawn with repetition.
void aux_zero_some(Rng &rng, std::vector<double> &s, int64_t n) {
    double draw_u = 0.0;
    rng.uniform(&draw_u, 1, 0.0, 1.0);
    const int64_t zeroed =
        std::min<int64_t>(n, 1 + static_cast<int64_t>(std::floor(static_cast<double>(n) * draw_u)));
    for (int64_t k = 0; k < zeroed; ++k) {
        rng.uniform(&draw_u, 1, 0.0, 1.0);
        s[static_cast<std::size_t>(std::min<int64_t>(
            zeroed - 1, static_cast<int64_t>(std::floor(static_cast<double>(zeroed) * draw_u))))] =
            0.0;
    }
}

/// The random shape matrix (n, n): a positive semidefinite matrix whose small singular values are
/// lifted, so it is not degenerate by accident (or degenerate on purpose), scaled to small entries.
CORA_FROM_NUMBERS Tensor aux_random_shape(Rng &rng, int64_t n, bool is_degenerate) {
    const Tensor A = aux_draw(rng, n, n);
    const Tensor S = A.matrix_transpose().matmul(A);
    const std::array<Tensor, 3> usv = ((S + S.matrix_transpose()) * 0.5).svd();
    std::vector<double> s = usv[1].data();
    const double largest = s.front(),
                 smallest = std::sqrt(resolve_tol(std::nullopt, S.dtype())) * largest;
    std::vector<double> u(s.size());
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] < smallest) {
            s[i] = largest + 0.5 * (largest - smallest) * u[i];
        }
    }
    if (is_degenerate) {
        aux_zero_some(rng, s, n);
    }
    Tensor Q = usv[0].multiply(Tensor::from_data(s, {1, n})).matmul(usv[0].matrix_transpose());
    Q = (Q + Q.matrix_transpose()) * 0.5;
    // entries beyond 10 in magnitude: scale the largest to 10
    const double biggest = std::max(std::abs(Q.min().item()), Q.max().item());
    constexpr double kMaxAbsValue = 10.0;
    if (Q.abs().max().item() > kMaxAbsValue) {
        Q = Q * (kMaxAbsValue / biggest);
    }
    return Q;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<Tensor> &center) {
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    if (!(!center || center->ndim() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random: the center must be a vector (n)"));
    }
    if (!(!(dimension && center) || center->shape()[0] == *dimension)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("generate_random: the center and the dimension differ"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Ellipsoid Ellipsoid::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                       const std::optional<Tensor> &center,
                                                       bool is_degenerate) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, center);
    }

    // 1. the dimension
    const int64_t n = dimension ? *dimension
                      : center  ? center->shape()[0]
                                : priv_random_dimension(rng, kMaxDimension);
    // 2. the center: given or randomly drawn
    const Tensor q = center ? *center : aux_draw(rng, n, 1).squeeze(-1);
    // 3. the shape matrix
    const Tensor Q = aux_random_shape(rng, n, is_degenerate);
    // 4. the ellipsoid
    return {q, Q};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
