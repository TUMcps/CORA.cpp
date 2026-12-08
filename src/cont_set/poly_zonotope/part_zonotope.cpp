// part_zonotope - a polynomial zonotope that contains the set, grouped by exponent patterns
//
// The dependent generators are grouped by their exponents in the factors ids, their pattern. Every
// group except the zero pattern gets a new factor t, which stands for the monomial of the chosen
// factors in [-1, 1]; the generator keeps its exponents in the other factors. For a pattern of only
// even exponents the monomial lies in [0, 1] and is (1 + t)/2: the generator is halved, and a copy
// of the halves without t is added in the second block. The result has the 2h dependent generators
// of the two blocks, the second block zero where no shift is needed. The chosen factors stay in the
// set with zero exponents. The groups are numbered in the order of the last occurrence of their
// pattern; the center and the independent generators are copied. The groups and the exponent matrix
// that CORA also returns are not returned (docs/cora-differences.md).
//
// Syntax:
//           S = pZ.part_zonotope(ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n, with h dependent generators
//           ids - the identifiers of the factors that are grouped, all in the set
//             (Error::wrong_value otherwise)
//
// Outputs:
//           S - a polynomial zonotope that contains the set, with one new factor per nonzero
//             pattern and dependent generators (2 h, n)
//
// See also: compact, restructure

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polyZonotope/partZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

using Pattern = std::vector<int>;

/// The factors of the identifiers that are grouped.
std::vector<bool> aux_chosen(const std::vector<int64_t> &id, const std::vector<int64_t> &ids) {
    std::vector<bool> chosen(id.size(), false);
    for (const int64_t one : ids) {
        chosen[std::size_t(priv_find_id(id, one))] = true;
    }
    return chosen;
}

/// The pattern of every generator in the chosen factors: its exponents there, 0 elsewhere.
std::vector<Pattern> aux_patterns(const Exponents &E, const std::vector<bool> &chosen, int64_t h) {
    const std::size_t p = chosen.size();
    std::vector<Pattern> pattern(std::size_t(h), Pattern(p, 0));
    for (int64_t j = 0; j < h; ++j) {
        for (std::size_t k = 0; k < p; ++k) {
            if (chosen[k]) {
                pattern[std::size_t(j)][k] = E[std::size_t(j)][k];
            }
        }
    }
    return pattern;
}

/// The distinct patterns, each at the place of its last occurrence.
std::vector<Pattern> aux_groups(const std::vector<Pattern> &pattern) {
    std::vector<Pattern> groups;
    for (const Pattern &one : pattern) {
        const auto it = std::find(groups.begin(), groups.end(), one);
        if (it != groups.end()) {
            groups.erase(it);
        }
        groups.push_back(one);
    }
    return groups;
}

/// The exponents of the two blocks of generators, and per generator whether it is halved (the
/// factor of the pattern is even and not all zero) and shifted.
struct Blocks {
    Exponents E;
    std::vector<double> halve, shifted;
};

/// The exponent columns of the two blocks: the first has the new factor of the pattern, the second
/// keeps the old factors only; the generators that are halved are also shifted.
Blocks aux_blocks(const Exponents &E_, const std::vector<Pattern> &pattern,
                  const std::vector<Pattern> &groups, const std::vector<bool> &chosen, int64_t n) {
    const std::size_t p = chosen.size(), g = groups.size(), h = pattern.size();
    Blocks b;
    b.halve.assign(h, 1.0);
    b.shifted.assign(h * std::size_t(n), 0.0);
    Exponents first_block, second_block;
    for (std::size_t j = 0; j < h; ++j) {
        const Pattern &pat = pattern[j];
        const bool zero = std::all_of(pat.begin(), pat.end(), [](int e) { return e == 0; });
        const bool even = std::all_of(pat.begin(), pat.end(), [](int e) { return e % 2 == 0; });
        b.halve[j] = even && !zero ? 0.5 : 1.0;
        if (even && !zero) {
            std::fill_n(b.shifted.begin() + int64_t(j) * n, n, 1.0);
        }
        Pattern e = E_[j];
        for (std::size_t k = 0; k < p; ++k) {
            if (chosen[k]) {
                e[k] = 0;
            }
        }
        // the first block's column: the new factor of the pattern
        Pattern col = e;
        col.resize(p + g, 0);
        if (!zero) {
            const auto at = std::find(groups.begin(), groups.end(), pat);
            col[p + std::size_t(at - groups.begin())] = 1;
        }
        // the second block's column keeps the old factors only
        first_block.push_back(std::move(col));
        e.resize(p + g, 0);
        second_block.push_back(std::move(e));
    }
    b.E = std::move(first_block);
    b.E.insert(b.E.end(), second_block.begin(), second_block.end());
    return b;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if an identifier is not in the set.
void aux_check_inputs(const std::vector<int64_t> &id, const std::vector<int64_t> &ids) {
    for (const int64_t one : ids) {
        if (!(priv_find_id(id, one) >= 0)) {
            CORA_FAIL(Error::wrong_value, "part_zonotope: the identifier " + std::to_string(one) +
                                              " is not in the set");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::part_zonotope(const std::vector<int64_t> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(id_, ids);
    }

    // 1. the factors that are grouped, and the pattern of every generator in them
    const int64_t h = num_dependent();
    // 2. the factors chosen
    const std::vector<bool> chosen = aux_chosen(id_, ids);
    // 3. the generator patterns
    const std::vector<Pattern> pattern = aux_patterns(E_, chosen, h);

    // 4. the distinct patterns, each at the place of its last occurrence, get a new factor each
    const std::vector<Pattern> groups = aux_groups(pattern);
    // 5. fresh identifiers
    std::vector<int64_t> id = priv_append_fresh_ids(id_, int64_t(groups.size()));

    // 6. per generator: halved or not, the exponent columns of both blocks
    Blocks b = aux_blocks(E_, pattern, groups, chosen, dim());

    // 7. the halves, then a copy where the generator is shifted, +0 elsewhere
    const Tensor w = Tensor::like(G_, b.halve, {h, 1}),
                 mask = Tensor::like(G_, b.shifted, {h, dim()});
    // 8. halved generators
    const Tensor halves = G_.multiply(w);
    // 9. the set
    return {c_,
            Tensor::concat({halves, Tensor::where(mask, halves, G_.zeros_like())}, -2),
            GI_,
            std::move(b.E),
            std::move(id),
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
