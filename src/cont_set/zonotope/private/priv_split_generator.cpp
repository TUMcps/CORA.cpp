// priv_split_generator - the two halves of a zonotope along one generator
//
// Their union is Z.
//
// Syntax:
//           auto [lower, upper] = priv_split_generator(Z, j);
//
// Inputs:
//           Z - zonotope (a batch splits member by member)
//           j - the generator, 0 <= j < m
//
// Outputs:
//           lower - the half with the center c - g_j/2, g_j halved
//           upper - the half with the center c + g_j/2, g_j halved
//
// See also: Zonotope::split, Zonotope::split_first_gen

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators G (..., m, n) with row j replaced by `half`.
Tensor aux_halve(const Tensor &G, int64_t j, const Tensor &half) {
    const int64_t m = G.size(-2);
    std::vector<Tensor> parts;
    if (j > 0) {
        parts.push_back(G.slice(-2, 0, j));
    }
    parts.push_back(half);
    if (j + 1 < m) {
        parts.push_back(G.slice(-2, j + 1, m));
    }
    return Tensor::concat(parts, -2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Zonotope> priv_split_generator(const Zonotope &Z, int64_t j) {
    // 1. the generators
    const Tensor &G = Z.generators();
    // 2. generator j halved
    const Tensor half = G.slice(-2, j, j + 1) * 0.5;
    // 3. the generators with generator j halved, in place
    const Tensor halved = aux_halve(G, j, half);
    // 4. the shift of the center, half of generator j
    const Tensor shift = half.squeeze(-2);
    // 5. the halves: the center moved down and up by the shift
    return {{Z.center() - shift, halved}, {Z.center() + shift, halved}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
