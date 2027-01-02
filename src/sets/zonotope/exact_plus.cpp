// exact_plus - the Minkowski sum with shared factors
//
// Two zonotopes with identifiers add the generators of equal identifiers, as the same factor; the
// other generators of both follow. Otherwise, and with k, the first r generators of both add by
// position: the points c + G b + c2 + G2 b with the same b on those r generators. The result is a
// subset of the sum.
//
// Syntax:
//           Zres = Z.exact_plus(Z2);
//           Zres = Z.exact_plus(Z2, k);
//
// Inputs:
//           Z - a zonotope of dimension n with m generators
//           Z2 - a zonotope of dimension n with m2 generators
//           k - at most this many generator pairs are added by position; optional, default: by the
//             identifiers, without identifiers all pairs that both have
//
// Outputs:
//           Zres - the zonotope with center c + c2. By identifiers: the generators of Z, each with
//             that of Z2 of its identifier added, then the rest of Z2. By position: r = min(m, m2,
//             k) generators added pairwise, then the rest of both; a pair keeps its identifier if
//             both have the same. Error::wrong_value without k if only one set has identifiers
//
// See also: plus, enclose, PolyZonotope::exact_plus

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/exactPlus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::exact_plus are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2, int64_t elem_rank,
                      const std::optional<int64_t> &k) {
    if (!(Z2.dim() == self.dim() && elem_rank == 1 && Z2.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!(!k || *k >= 0)) {
        CORA_FAIL(Error::wrong_value, "k must be nonnegative, got " + std::to_string(*k));
    }
    if (!(k || self.has_ids() == Z2.has_ids())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("one zonotope has generator identifiers and the other none: give "
                              "both identifiers (Zonotope(c, G, id)), or k to add the first "
                              "generators by position"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// For two sets with identifiers: per generator of Z the generator of Z2 of the same identifier,
/// else m2 (none), and the generators of Z2 that Z does not have.
std::pair<std::vector<int64_t>, std::vector<int64_t>> aux_match(const std::vector<int64_t> &id,
                                                                const std::vector<int64_t> &id2) {
    const int64_t m2 = int64_t(id2.size());
    std::unordered_map<int64_t, int64_t> at;
    for (int64_t j = 0; j < m2; ++j) {
        at.emplace(id2[std::size_t(j)], j);
    }
    std::vector<int64_t> partner(id.size(), m2), rest;
    std::vector<char> used(id2.size(), 0);
    for (std::size_t i = 0; i < id.size(); ++i) {
        if (const auto found = at.find(id[i]); found != at.end()) {
            partner[i] = found->second;
            used[std::size_t(found->second)] = 1;
        }
    }
    for (int64_t j = 0; j < m2; ++j) {
        if (!used[std::size_t(j)]) {
            rest.push_back(j);
        }
    }
    return {partner, rest};
}

/// The sum by identifiers.
Zonotope aux_sum_by_ids(const Zonotope &Z, const Zonotope &Z2) {
    const auto [partner, rest] = aux_match(Z.ids(), Z2.ids());
    const Tensor &G = Z.generators(), &G2 = Z2.generators();
    // the partners of the generators of Z, a zero row for those without one
    Shape zero = G2.shape();
    zero[zero.size() - 2] = 1;
    const Tensor added = G + Tensor::concat({G2, G2.zeros_like(zero)}, -2).take(partner, -2);
    // the generators of Z2 alone, in the batch of the sum
    Shape shape = added.shape();
    shape[shape.size() - 2] = int64_t(rest.size());
    Tensor alone = G2.take(rest, -2);
    alone = alone.shape() == shape ? alone : alone.broadcast_to(shape);
    const Zonotope S{Z.center() + Z2.center(), Tensor::concat({added, alone}, -2)};
    IdList id(Z.ids().begin(), Z.ids().end());
    for (const int64_t j : rest) {
        id.emplace_back(Z2.ids()[std::size_t(j)]);
    }
    return priv_set_ids(S, id);
}

/// The identifiers of the sum by position with `shared` pairs of m and m2 generators: a pair keeps
/// the identifier that both have, the others theirs.
IdList aux_ids_by_position(const Zonotope &Z, const Zonotope &Z2, int64_t shared) {
    const int64_t m = Z.nr_generators(), m2 = Z2.nr_generators();
    const auto of = [](const Zonotope &S, int64_t i) {
        return S.has_ids() ? std::optional<int64_t>(S.ids()[std::size_t(i)]) : std::nullopt;
    };
    IdList id;
    for (int64_t i = 0; i < shared; ++i) {
        id.push_back(of(Z, i) == of(Z2, i) ? of(Z, i) : std::nullopt);
    }
    for (int64_t i = shared; i < m; ++i) {
        id.push_back(of(Z, i));
    }
    for (int64_t i = shared; i < m2; ++i) {
        id.push_back(of(Z2, i));
    }
    return id;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::exact_plus(const Zonotope &Z2, std::optional<int64_t> k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, elem_rank_, k);
    }

    // 1. with identifiers on both and no k: equal identifiers are the same factor
    if (!k && id_ && Z2.id_) {
        return aux_sum_by_ids(*this, Z2);
    }
    // 2. generators of the second set
    const Tensor &G2 = Z2.generators();
    // 3. numbers of generators
    const int64_t m = G_.size(-2), m2 = G2.size(-2);
    // 4. how many generators are added in pairs
    const int64_t shared = std::min({m, m2, k.value_or(std::min(m, m2))});
    // 5. the added pairs
    const Tensor paired = G_.slice(-2, 0, shared) + G2.slice(-2, 0, shared);
    // 6. zonotope: the pairs, then the rest of both
    const Zonotope S{
        c_ + Z2.center(),
        Tensor::concat({paired, G_.slice(-2, shared, m), G2.slice(-2, shared, m2)}, -2)};
    // 7. with identifiers if a set has them
    return id_ || Z2.id_ ? priv_set_ids(S, aux_ids_by_position(*this, Z2, shared)) : S;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
