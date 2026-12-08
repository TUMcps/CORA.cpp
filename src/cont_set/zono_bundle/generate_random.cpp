// generate_random - a random zonotope bundle
//
// All members are random zonotopes about one random center p, each moved by a random part of the
// vector from p to a support point of a random direction, so p stays inside every member.
//
// Syntax:
//           bundle = ZonoBundle::generate_random(rng);
//           bundle = ZonoBundle::generate_random(rng, dimension);
//           bundle = ZonoBundle::generate_random(rng, dimension, nr_zonotopes);
//
// Inputs:
//           rng - the random number generator
//           dimension - the dimension n, at least 1 (Error::wrong_value otherwise); optional,
//             default: a random number from 1 to 10
//           nr_zonotopes - the number k of members, at least 1 (Error::wrong_value otherwise);
//             optional, default: a random number from 2 to 5
//
// Outputs:
//           bundle - k zonotopes of dimension n with a common point
//
// See also: Zonotope::generate_random

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@zonoBundle/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_random_dimension.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::generate_random are wrong.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<int64_t> &nr_zonotopes) {
    if (!(!dimension || *dimension >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: the dimension must be at least 1, got " +
                                          std::to_string(*dimension));
    }
    if (!(!nr_zonotopes || *nr_zonotopes >= 1)) {
        CORA_FAIL(Error::wrong_value, "generate_random: nr_zonotopes must be at least 1, got " +
                                          std::to_string(*nr_zonotopes));
    }
}

/// The number of zonotopes: given, else 2 to 5 (the draw is made either way).
int64_t aux_count(Rng &rng, const std::optional<int64_t> &nr_zonotopes) {
    double draw = 0.0;
    rng.uniform(&draw, 1, 0.0, 4.0);
    return nr_zonotopes ? *nr_zonotopes : 2 + int64_t(draw);
}

/// The point the members share, standard normal in n coordinates.
std::vector<double> aux_common_point(Rng &rng, int64_t n) {
    std::vector<double> p(static_cast<std::size_t>(n));
    rng.normal(p.data(), p.size(), 1.0);
    return p;
}

/// A random zonotope centered at the point p, moved by a random part of the way to a vertex of
/// itself in a random direction.
CORA_FROM_NUMBERS Zonotope aux_member(Rng &rng, int64_t n, const std::vector<double> &p) {
    const Tensor center = Tensor::from_data(p, {n});
    const Zonotope Z = Zonotope::generate_random(rng, n, center);
    std::vector<double> d(static_cast<std::size_t>(n)), s(1);
    rng.uniform(d.data(), d.size(), 0.0, 1.0);
    rng.uniform(s.data(), 1, 0.0, 1.0);
    const Tensor direction = Tensor::like(center, d, {n, 1});
    const Tensor v = Z.center() + Z.generators()
                                      .matrix_transpose()
                                      .matmul(Z.generators().matmul(direction).sign())
                                      .squeeze(-1);
    return Z + (v - center) * s[0];
}

/// The k members: each a random zonotope through the point p.
CORA_FROM_NUMBERS std::vector<Zonotope> aux_members(Rng &rng, int64_t n, int64_t k,
                                                    const std::vector<double> &p) {
    std::vector<Zonotope> members;
    members.reserve(std::size_t(k));
    for (int64_t i = 0; i < k; ++i) {
        members.push_back(aux_member(rng, n, p));
    }
    return members;
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ZonoBundle ZonoBundle::generate_random(Rng &rng, std::optional<int64_t> dimension,
                                                         std::optional<int64_t> nr_zonotopes) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, nr_zonotopes);
    }

    // 1. the dimension
    const int64_t n = dimension ? *dimension : priv_random_dimension(rng);
    // 2. the number of zonotopes
    const int64_t k = aux_count(rng, nr_zonotopes);
    // 3. the point that all members contain
    const std::vector<double> p = aux_common_point(rng, n);
    // 4. each member is a random zonotope through the point
    std::vector<Zonotope> members = aux_members(rng, n, k, p);
    // 5. the bundle
    return ZonoBundle(std::move(members));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
