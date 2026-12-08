// exact_plus - the Minkowski sum with the coefficients of the first generators shared
//
// The first r generators of both zonotopes add pairwise, the other generators of both follow: the
// points c + G b + c2 + G2 b with the same b on those r generators. The result is a subset of the
// sum.
//
// Syntax:
//           Zres = Z.exact_plus(Z2);
//           Zres = Z.exact_plus(Z2, k);
//
// Inputs:
//           Z - a zonotope of dimension n with m generators
//           Z2 - a zonotope of dimension n with m2 generators
//           k - at most this many generator pairs are added; optional, default: all that both have
//
// Outputs:
//           Zres - the zonotope with center c + c2 and r = min(m, m2, k) generators added pairwise
//
// See also: plus, enclose

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/exactPlus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::exact_plus are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2, int64_t elem_rank,
                      const std::optional<int64_t> &k) {
    if (!(Z2.dim() == self.dim() && elem_rank == 1 && Z2.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "exact_plus: the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!(!k || *k >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "exact_plus: k must be nonnegative, got " + std::to_string(*k));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::exact_plus(const Zonotope &Z2, std::optional<int64_t> k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, elem_rank_, k);
    }

    // 1. generators of the second set
    const Tensor &G2 = Z2.generators();
    // 2. numbers of generators
    const int64_t m = G_.size(-2), m2 = G2.size(-2);
    // 3. how many generators are added in pairs
    const int64_t shared = std::min({m, m2, k.value_or(std::min(m, m2))});
    // 4. the added pairs
    const Tensor paired = G_.slice(-2, 0, shared) + G2.slice(-2, 0, shared);
    // 5. zonotope: the pairs, then the rest of both
    return {c_ + Z2.center(),
            Tensor::concat({paired, G_.slice(-2, shared, m), G2.slice(-2, shared, m2)}, -2)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
