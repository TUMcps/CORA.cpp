// generate_random - a random ellipsoid, as CORA's ellipsoid.generateRandom
//
// Q = A'A for a Gaussian A (n, n), its singular values below sqrt(tol) of the largest lifted, one
// to three of them set to 0 for a degenerate ellipsoid, and Q scaled to entries below 10. The
// dimension is given, else the length of the center, else uniform in 1..30; the center (n) is
// N(0, 1)^n.
//
// Syntax:
//           E = Ellipsoid::generate_random(rng);
//           E = Ellipsoid::generate_random(rng, n);
//           E = Ellipsoid::generate_random(rng, n, center);
//           E = Ellipsoid::generate_random(rng, n, center, is_degenerate);
//
// Inputs:
//           rng - the generator of the random numbers
//           n, is_degenerate, center - optional: CORA's Dimension, IsDegenerate, Center (n)
//
// Outputs:
//           E - the ellipsoid
//
// See also: Zonotope::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/rng.h"

#include "cont_set/cont_set/private/priv_random_dimension.h"
#include "global/format.h"

#include <algorithm>
#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<Tensor> &center) {
    if (!(!dimension || *dimension >= 1))
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    if (!(!center || center->ndim() == 1))
        CORA_FAIL(Error::wrong_value,
                  std::string("generate_random: the center must be a vector (n)"));
    if (!(!(dimension && center) || center->shape()[0] == *dimension))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("generate_random: the center and the dimension differ"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Ellipsoid Ellipsoid::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                       const std::optional<Tensor> &center,
                                                       bool is_degenerate) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(dimension, center);

    // 1. largest dimension
    constexpr int64_t kMaxDimension = 30; // CORA's maxdim
    // 2. the dimension
    const int64_t n = dimension ? *dimension
                      : center  ? center->shape()[0]
                                : priv_random_dimension(rng, kMaxDimension);
    // 3. the draw
    const auto draw = [&](int64_t rows, int64_t cols) {
        std::vector<double> values(static_cast<std::size_t>(rows * cols));
        rng.normal(values.data(), values.size(), 1.0);
        return Tensor::from_data(values, {rows, cols});
    };
    // 4. the center
    const Tensor q = center ? *center : draw(n, 1).squeeze(-1);
    // 5. a random matrix
    const Tensor A = draw(n, n);
    // 6. a positive semidefinite matrix
    const Tensor S = A.matrix_transpose().matmul(A);
    // 7. lift the small singular values, so Q is not degenerate by accident
    const std::array<Tensor, 3> usv = ((S + S.matrix_transpose()) * 0.5).svd();
    // 8. singular values
    std::vector<double> s = usv[1].data();
    // 9. the largest
    const double largest = s.front(),
                 smallest = std::sqrt(resolve_tol(std::nullopt, S.dtype())) * largest;
    // 10. random weights
    std::vector<double> u(s.size());
    // 11. draw
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    // 12. lift the small ones
    for (std::size_t i = 0; i < s.size(); ++i)
        if (s[i] < smallest) s[i] = largest + 0.5 * (largest - smallest) * u[i];
    // 13. degenerate
    if (is_degenerate) {
        // randi(n) of the values are zeroed, at randi(n_d) positions drawn with repetition
        double draw_u = 0.0;
        rng.uniform(&draw_u, 1, 0.0, 1.0);
        const int64_t zeroed = std::min<int64_t>(
            n, 1 + static_cast<int64_t>(std::floor(static_cast<double>(n) * draw_u)));
        for (int64_t k = 0; k < zeroed; ++k) {
            rng.uniform(&draw_u, 1, 0.0, 1.0);
            s[static_cast<std::size_t>(std::min<int64_t>(
                zeroed - 1,
                static_cast<int64_t>(std::floor(static_cast<double>(zeroed) * draw_u))))] = 0.0;
        }
    }
    // 14. the shape matrix
    Tensor Q = usv[0].multiply(Tensor::from_data(s, {1, n})).matmul(usv[0].matrix_transpose());
    // 15. symmetric
    Q = (Q + Q.matrix_transpose()) * 0.5;
    // 16. entries beyond 10 in magnitude: scale the largest to 10
    const double biggest = std::max(std::abs(Q.min().item()), Q.max().item());
    // 17. the largest entry
    constexpr double kMaxAbsValue = 10.0;
    // 18. scaled
    if (Q.abs().max().item() > kMaxAbsValue) Q = Q * (kMaxAbsValue / biggest);
    // 19. the ellipsoid
    return {q, Q};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
