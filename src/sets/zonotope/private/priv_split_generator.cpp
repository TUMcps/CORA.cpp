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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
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


/// The two halves; the halved generator j is a new factor, its own in each of them.
std::pair<Zonotope, Zonotope> aux_halves(const Zonotope &Z, const Tensor &shift,
                                         const Tensor &halved, int64_t j) {
    const Zonotope lower(Z.center() - shift, halved), upper(Z.center() + shift, halved);
    if (!Z.has_ids()) {
        return {lower, upper};
    }
    std::vector<int64_t> source(static_cast<std::size_t>(Z.nr_generators()));
    std::iota(source.begin(), source.end(), int64_t(0));
    source[std::size_t(j)] = -1;
    return {priv_source_ids(lower, Z, source), priv_source_ids(upper, Z, source)};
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
    return aux_halves(Z, shift, halved, j);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
