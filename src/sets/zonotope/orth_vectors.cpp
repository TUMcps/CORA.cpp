// orth_vectors - unit vectors orthogonal to the generators of a zonotope
//
// With fewer generators than dimensions, n - m orthonormal vectors that are orthogonal to all m
// generators: the singular vectors of G' G of the smallest singular values (CORA draws random
// vectors and takes generalized cross products, so its result varies from call to call and is
// undefined for dependent generators). With at least n generators there are none. Not a batch.
//
// Syntax:
//           V = Z.orth_vectors();
//
// Inputs:
//           Z - a zonotope of dimension n
//
// Outputs:
//           V - the vectors, one per row (max(n - m, 0), n)
//
// See also: generators, rank

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/orthVectors.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::orth_vectors are wrong.
void aux_check_inputs(const Tensor &G) {
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::orth_vectors() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_);
    }

    // 1. how many vectors are needed
    const int64_t n = dim(), count = std::max<int64_t>(n - nr_generators(), 0);
    // 2. the singular vectors of G' G, the largest singular value first
    const Tensor U = G_.matrix_transpose().matmul(G_).svd()[0];
    // 3. the last ones are orthogonal to every generator
    return U.slice(-1, n - count, n).matrix_transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
