// poly_zonotope - the polynomial zonotope of a list of Taylor models
//
// Model i of the list is coordinate i. The variables a_1, ..., a_k of the models (k the largest
// number of variables in the list) become the factors with the identifiers 1, ..., k, so that
// the models keep sharing them. Every term of degree at least 1 is a dependent generator with
// its coefficient in coordinate i; the constant term joins the center. The remainder [rl, ru] of
// model i adds (rl + ru)/2 to the center and the independent generator (ru - rl)/2 e_i. The set
// is the set of the models: exact.
//
// Syntax:
//           pZ = Taylm::poly_zonotope(T);
//
// Inputs:
//           T - the Taylor models of the n coordinates, a list (Error::wrong_value if empty)
//
// Outputs:
//           pZ - the polynomial zonotope of dimension n over the identifiers 1, ..., k
//
// Guarantee: exact
//
// See also: from_poly_zonotope, con_poly_zono, PolyZonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The generators of the models: one row (n numbers) per term of degree at least 1, its
/// exponents over k factors, and the center with the constant terms and the remainders.
struct Parts {
    std::vector<double> c, G, GI;
    Exponents E;
};

/// The number k of variables: the most that a model of the list has.
int64_t aux_num_vars(const std::vector<Taylm> &T) {
    int64_t k = 0;
    for (const Taylm &t : T) {
        k = std::max(k, t.num_vars());
    }
    return k;
}

/// Adds model i to the parts: its terms as generators of coordinate i (the constant to the
/// center), its remainder as center and independent generator.
void aux_add_model(const Taylm &t, std::size_t i, std::size_t n, std::size_t k, Parts &parts) {
    for (const auto &[m, coef] : t.get_coef()) {
        if (std::all_of(m.begin(), m.end(), [](int e) { return e == 0; })) {
            parts.c[i] += coef;
            continue;
        }
        // the exponents over the k factors and the generator in coordinate i
        std::vector<int> e(k, 0);
        std::copy(m.begin(), m.end(), e.begin());
        parts.E.push_back(e);
        std::vector<double> g(n, 0.0);
        g[i] = coef;
        parts.G.insert(parts.G.end(), g.begin(), g.end());
    }
    const auto [lo, hi] = t.remainder();
    parts.c[i] += (lo + hi) / 2.0;
    parts.GI[i * n + i] = (hi - lo) / 2.0;
}

/// The identifiers 1, ..., k of the variables.
std::vector<int64_t> aux_ids(std::size_t k) {
    std::vector<int64_t> id(k);
    for (std::size_t r = 0; r < k; ++r) {
        id[r] = int64_t(r) + 1;
    }
    return id;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the list of Taylm::poly_zonotope is empty.
void aux_check_inputs(const std::vector<Taylm> &T) {
    if (!(!T.empty())) {
        CORA_FAIL(Error::wrong_value, "the list of Taylor models must not be empty");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS PolyZonotope Taylm::poly_zonotope(const std::vector<Taylm> &T) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T);
    }

    // 1. the dimension and the number of factors
    const std::size_t n = T.size(), k = std::size_t(aux_num_vars(T));
    // 2. the center, and an independent generator per coordinate for the remainders
    Parts parts{std::vector<double>(n, 0.0), {}, std::vector<double>(n * n, 0.0), {}};
    // 3. the terms and the remainder of every model
    for (std::size_t i = 0; i < n; ++i) {
        aux_add_model(T[i], i, n, k, parts);
    }
    // 4. the set over the identifiers 1, ..., k: equal exponents merge, zero generators go
    return {Tensor::from_data(parts.c, {int64_t(n)}),
            Tensor::from_data(parts.G, {int64_t(parts.E.size()), int64_t(n)}),
            Tensor::from_data(parts.GI, {int64_t(n), int64_t(n)}), parts.E, aux_ids(k)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
