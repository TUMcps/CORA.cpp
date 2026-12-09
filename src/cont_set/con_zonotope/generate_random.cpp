// generate_random - a random constrained zonotope
//
// A random zonotope gives the center and the generators. The constraints are satisfied by a random
// point x0 of the box [-1, 1]^m of the factors: A x0 = b for a random A with entries in [-5, 5].
// The set is therefore not empty.
//
// Syntax:
//           ConZonotope cz = ConZonotope::generate_random(rng);
//           ConZonotope cz = ConZonotope::generate_random(rng, dimension);
//           ConZonotope cz = ConZonotope::generate_random(rng, dimension, center);
//           ConZonotope cz = ConZonotope::generate_random(rng, dimension, center, nr_generators);
//           ConZonotope cz = ConZonotope::generate_random(rng, dimension, center, nr_generators,
//             nr_constraints);
//
// Inputs:
//           rng - the random number generator
//           dimension - dimension n >= 1; optional, default: that of center, else uniform in 1..10
//           center - center (n); optional, default: 5 times a standard normal vector
//           nr_generators - number of generators, nonnegative; optional, default 2 n
//           nr_constraints - number of constraints, nonnegative; optional, default uniform in
//             0..nr_generators - n
//
// Outputs:
//           cz - the random constrained zonotope, without constraints if there are none
//
// See also: Zonotope::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_random_dimension.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The number of constraints: given, else one of 0 .. m - n.
int64_t aux_nr_constraints(Rng &rng, const std::optional<int64_t> &given, int64_t n, int64_t m) {
    if (given) {
        return *given;
    }
    if (m <= n) {
        return 0;
    }
    double draw = 0.0;
    rng.uniform(&draw, 1, 0.0, double(m - n + 1));
    return int64_t(draw);
}

/// The zonotope with p random constraints that a random point of the unit box satisfies.
ConZonotope aux_constrain(Rng &rng, const Zonotope &Z, int64_t p) {
    const int64_t m = Z.nr_generators();
    std::vector<double> x0(static_cast<std::size_t>(m)), A(static_cast<std::size_t>(p * m));
    rng.uniform(x0.data(), x0.size(), -1.0, 1.0);
    rng.uniform(A.data(), A.size(), -5.0, 5.0);
    const Tensor Ae = Tensor::like(Z.center().expand_dims(-1), A, {p, m});
    return {Z.center(), Z.generators(), Ae,
            Ae.matmul(Tensor::like(Z.center().expand_dims(-1), x0, {m, 1})).squeeze(-1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<int64_t> &nr_generators,
                      const std::optional<int64_t> &nr_constraints) {
    // the sizes are checked before anything is drawn
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    if (!(!nr_generators || *nr_generators >= 0)) {
        CORA_FAIL(Error::wrong_value, "generate_random: nr_generators must be nonnegative, got " +
                                          std::to_string(*nr_generators));
    }
    if (!(!nr_constraints || *nr_constraints >= 0)) {
        CORA_FAIL(Error::wrong_value, "generate_random: nr_constraints must be nonnegative, got " +
                                          std::to_string(*nr_constraints));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConZonotope ConZonotope::generate_random(Rng &rng,
                                                           std::optional<int64_t> dimension,
                                                           const std::optional<Tensor> &center,
                                                           std::optional<int64_t> nr_generators,
                                                           std::optional<int64_t> nr_constraints) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, nr_generators, nr_constraints);
    }

    // 1. dimension: given, from the center, or drawn
    const int64_t n =
        dimension ? *dimension : (center ? center->size(-1) : priv_random_dimension(rng));
    // 2. number of generators
    const int64_t m = nr_generators ? *nr_generators : 2 * n;
    // 3. number of constraints
    const int64_t p = aux_nr_constraints(rng, nr_constraints, n, m);
    // 4. the zonotope without constraints
    const Zonotope Z = Zonotope::generate_random(rng, n, center, m);
    // 5. no constraint: the zonotope as it is
    if (p == 0) {
        return ConZonotope(Z);
    }
    // 6. constraints that a random point of the unit box satisfies
    return aux_constrain(rng, Z, p);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
