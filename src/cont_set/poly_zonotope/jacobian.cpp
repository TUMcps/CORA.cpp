// jacobian - the derivatives of a polynomial zonotope along its factors
//
// The dependent part is a sum of generators g_i times the monomial x^E_i. Its derivative along the
// factor k has the generator E[i][k] g_i for the generator i, with the exponent of k lowered by
// one; a generator that does not use the factor becomes a zero generator of the same exponents, and
// a multiple is the generator added E[i][k] times, one copy after the other. The derivative has the
// center 0, no independent generators, and the identifiers of the set; the generators are kept as
// they are, none is merged or dropped.
//
// Syntax:
//           D = pZ.jacobian();
//           D = pZ.jacobian(ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           ids - the identifiers of the factors to differentiate by; Error::wrong_value if the set
//             lacks one; optional, default: all, in the order of the set
//
// Outputs:
//           D - one polynomial zonotope per factor, a list in the order of ids
//
// See also: get_subset, split_dep_factor

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/jacobian.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The derivative of S by the factor in row k: the multiples E[k, i] of generator i, added from the
/// last copy to the first, with the exponent of the factor lowered.
PolyZonotope aux_derivative(const PolyZonotope &S, int64_t k) {
    const Exponents &E_in = S.exponents();
    std::vector<Tensor> rows;
    rows.reserve(E_in.size());
    Exponents E = E_in;
    for (std::size_t i = 0; i < E_in.size(); ++i) {
        Tensor sum = S.center().zeros_like();
        const Tensor g = S.generators().slice(-2, int64_t(i), int64_t(i) + 1).squeeze(-2);
        for (int m = 0; m < E_in[i][std::size_t(k)]; ++m) {
            sum = g + sum;
        }
        rows.push_back(sum.expand_dims(-2));
        E[i][std::size_t(k)] = std::max(E_in[i][std::size_t(k)] - 1, 0);
    }
    const Tensor G = rows.empty() ? S.generators() : Tensor::concat(rows, -2);
    return {S.center().zeros_like(),
            G,
            S.independent_generators().zeros_like({0, S.dim()}),
            std::move(E),
            S.ids(),
            detail::Verbatim{}};
}

/// The derivatives by the factors with the identifiers chosen.
std::vector<PolyZonotope> aux_derivatives(const PolyZonotope &S,
                                          const std::vector<int64_t> &chosen) {
    std::vector<PolyZonotope> out;
    out.reserve(chosen.size());
    for (const int64_t id : chosen) {
        out.push_back(aux_derivative(S, priv_find_id(S.ids(), id)));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if an identifier to differentiate by is not in the set.
void aux_check_inputs(const std::vector<int64_t> &id,
                      const std::optional<std::vector<int64_t>> &ids) {
    for (const int64_t one : ids ? *ids : id) {
        if (!(priv_find_id(id, one) >= 0)) {
            CORA_FAIL(Error::wrong_value,
                      "jacobian: the identifier " + std::to_string(one) + " is not in the set");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<PolyZonotope>
PolyZonotope::jacobian(const std::optional<std::vector<int64_t>> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(id_, ids);
    }

    // 1. the identifiers to differentiate by
    const std::vector<int64_t> chosen = ids ? *ids : id_;
    // 2. one derivative per identifier
    return aux_derivatives(*this, chosen);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
