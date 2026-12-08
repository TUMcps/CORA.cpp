// cubic_map - an enclosure of the image of constrained zonotopes under a cubic map
//
//           z_i = sum_k x_k (x' T[i][k] x)
//
// The image of the factors is enclosed by a zonotope of the monomials of the factors, each a new
// free factor, the linear ones first. The constraints of every set stay on the factors of its own
// linear monomials. All constraints are kept, also those on a factor that the map does not depend
// on, which is needed for an enclosure (docs/cora-differences.md). The factors are not rescaled
// first, which would only make the result smaller. Not a batch if there are constraints.
//
// Syntax:
//           cZres = cz.cubic_map(T);
//           cZres = cz.cubic_map(T, ind);
//           cZres = cz.cubic_map(cz2, cz3, T);
//           cZres = cz.cubic_map(cz2, cz3, T, ind);
//
// Inputs:
//           cz - constrained zonotope of dimension n; the set of the first factor x1
//           T - the cubic map: T[i][k] is the (n, n) matrix k of output i
//           ind - for every output i the indices k that enter it; default: all
//           cz2 - the set of the second factor, (x1' T x2) x3
//           cz3 - the set of the third factor
//
// Outputs:
//           cZres - the constrained zonotope that encloses the image; its linear monomials come
//             first
//
// See also: Zonotope::cubic_map, quad_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns of the generators of a product of the sets of the sizes m[0], m[1], m[2] that
/// hold the linear monomial of factor j of set s: the monomials are ordered by the third set's
/// index, then the second's, then the first's, the center first.
std::vector<int64_t> aux_linear_positions(const std::array<int64_t, 3> &m, int s) {
    const int64_t N1 = m[0] + 1, Nq = N1 * (m[1] + 1);
    const int64_t stride = s == 0 ? 1 : s == 1 ? N1 : Nq;
    std::vector<int64_t> positions;
    positions.reserve(static_cast<std::size_t>(m[s]));
    // monomial index (factor + 1) * stride, and the center is not a generator
    for (int64_t j = 0; j < m[s]; ++j) {
        positions.push_back((j + 1) * stride - 1);
    }
    return positions;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::cubic_map are wrong.
void aux_check_inputs(const ConZonotope &self, const std::vector<std::vector<Tensor>> &T,
                      const std::vector<std::vector<int64_t>> &ind) {
    const std::string problem = priv_cubic_map_problem(T, ind, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::wrong_value, "cubic_map: " + problem);
    }
}

/// Raises if the inputs of ConZonotope::cubic_map are wrong.
void aux_check_inputs(const ConZonotope &self, const std::vector<std::vector<Tensor>> &T,
                      const std::vector<std::vector<int64_t>> &ind, const ConZonotope &cz2,
                      const ConZonotope &cz3) {
    const std::string problem = priv_cubic_map_problem(T, ind, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::wrong_value, "cubic_map: " + problem);
    }
    if (!(cz2.dim() == self.dim() && cz3.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "cubic_map: the sets differ in dimension, " + std::to_string(self.dim()) + ", " +
                      std::to_string(cz2.dim()) + " and " + std::to_string(cz3.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::cubic_map(const std::vector<std::vector<Tensor>> &T,
                                   const std::vector<std::vector<int64_t>> &ind) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, T, ind);
    }

    // 1. the map of the set without its constraints
    const Zonotope Z = Zonotope(c_, G_).cubic_map(T, ind);
    // 2. the monomials of the factors alone are the first generators, the others are free
    return {Z.center(), Z.generators(), F_.pad_left(Z.nr_generators() - G_.size(-2))};
}

ConZonotope ConZonotope::cubic_map(const ConZonotope &cz2, const ConZonotope &cz3,
                                   const std::vector<std::vector<Tensor>> &T,
                                   const std::vector<std::vector<int64_t>> &ind) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, T, ind, cz2, cz3);
    }

    // 1. the map of the three sets without their constraints
    const Zonotope Z = Zonotope(c_, G_).cubic_map(Zonotope(cz2.c(), cz2.generators()),
                                                  Zonotope(cz3.c(), cz3.generators()), T, ind);
    // 2. the number of generators
    const int64_t total = Z.nr_generators();
    // 3. the three sets
    const std::array<const ConZonotope *, 3> sets{this, &cz2, &cz3};
    // 4. the factors of the three sets are stacked
    const std::array<int64_t, 3> sizes{G_.size(-2), cz2.nr_generators(), cz3.nr_generators()};
    // 5. the rows of each set, on its own factors (lifted to the columns of its linear monomials)
    Polytope F = sets[0]->factor_polytope().lift(total, aux_linear_positions(sizes, 0));
    // 6. stack the rows
    for (int s = 1; s < 3; ++s) {
        F = F.stack_rows(sets[s]->factor_polytope().lift(total, aux_linear_positions(sizes, s)));
    }
    // 7. the set
    return {Z.center(), Z.generators(), F};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
