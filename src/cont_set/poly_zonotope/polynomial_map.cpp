// polynomial_map - the image of a polynomial zonotope under a polynomial map
//
// The map is
//
//           z_i = sum_t coeff[i, t] prod_j x_j^E[t][j]
//
// The independent generators become dependent first, each on a factor of its own, so that every
// product is exact over the shared factors. A term of exponent 0 goes to the center. For the other
// terms the coordinates are multiplied one after the other, each as often as its exponent says,
// lowest coordinate first; the products are scaled by the coefficients and added by exact_plus. The
// image is a subset of what CORA gives, which multiplies pairs of coordinates by quad_map and keeps
// the independent part independent (docs/cora-differences.md).
//
// Syntax:
//           S = pZ.polynomial_map(coeff, E);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           coeff - the coefficients (m, T), one column per term; Error::wrong_value if the number
//             of columns is not the number of terms
//           E - the exponents of the terms: E[t] has one nonnegative exponent per coordinate (n)
//             (Error::wrong_value otherwise)
//
// Outputs:
//           S - the image, of dimension m
//
// See also: quad_map, cubic_map, exact_plus

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polyZonotope/polyMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set with equal exponents merged and zero generators dropped (the constructor), constants in
/// the center.
PolyZonotope aux_tidy(const PolyZonotope &S) {
    return priv_fold_constants(
        {S.center(), S.generators(), S.independent_generators(), S.exponents(), S.ids()});
}


// Steps -------------------------------------------------------------------------------------------

/// The terms of exponent 0 (the constant) and the other terms.
struct Terms {
    std::vector<int64_t> constant, other;
};

/// Splits the terms by whether all their exponents are 0.
Terms aux_split_terms(const Exponents &E) {
    Terms out;
    for (std::size_t t = 0; t < E.size(); ++t) {
        (std::all_of(E[t].begin(), E[t].end(), [](int e) { return e == 0; }) ? out.constant
                                                                             : out.other)
            .push_back(int64_t(t));
    }
    return out;
}

/// The product of the coordinates of D, each as often as the exponents say.
PolyZonotope aux_monomial(const PolyZonotope &D, const std::vector<int> &exponents) {
    std::optional<PolyZonotope> product;
    for (int64_t j = 0; j < D.dim(); ++j) {
        for (int e = 0; e < exponents[std::size_t(j)]; ++e) {
            const PolyZonotope xj = D.project({j}).as<PolyZonotope>();
            // the product, its equal exponents merged and its constants in the center
            product = product ? aux_tidy(priv_multiply(*product, xj)) : xj;
        }
    }
    return *product;
}

/// The sum of the monomials of the given terms, each times its column of coefficients.
std::optional<PolyZonotope> aux_sum_terms(const PolyZonotope &D, const Tensor &coeff,
                                          const Exponents &E, const std::vector<int64_t> &terms) {
    std::optional<PolyZonotope> result;
    for (const int64_t t : terms) {
        const PolyZonotope term =
            aux_monomial(D, E[std::size_t(t)]).linear_map(coeff.slice(-1, t, t + 1));
        result = result ? result->exact_plus(term) : term;
    }
    return result;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::polynomial_map are wrong.
void aux_check_inputs(const Tensor &coeff, const Exponents &E, int64_t n) {
    if (!(coeff.ndim() == 2 && coeff.shape()[1] == int64_t(E.size()))) {
        CORA_FAIL(Error::wrong_value, "polynomial_map: coeff must have one column per term (" +
                                          std::to_string(E.size()) + "), got " +
                                          shape_text(coeff.shape()));
    }
    for (const std::vector<int> &term : E) {
        if (!(int64_t(term.size()) == n)) {
            CORA_FAIL(Error::wrong_value,
                      "polynomial_map: every term needs one exponent per coordinate (" +
                          std::to_string(n) + ")");
        }
        if (!(std::all_of(term.begin(), term.end(), [](int e) { return e >= 0; }))) {
            CORA_FAIL(Error::wrong_value,
                      std::string("polynomial_map: the exponents must be nonnegative"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::polynomial_map(const Tensor &coeff, const Exponents &E) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(coeff, E, dim());
    }

    // 1. the rounding absorbed
    const PolyZonotope D = priv_absorb_rounding(*this);
    // 2. the constant terms and the others
    const Terms terms = aux_split_terms(E);
    // 3. the constant: the coefficients of the terms of exponent 0, added up
    const Tensor c = terms.constant.empty()
                         ? coeff.zeros_like({coeff.shape()[0]})
                         : priv_rows(coeff.matrix_transpose(), terms.constant).sum(-2);
    // 4. the other terms, summed
    const std::optional<PolyZonotope> result = aux_sum_terms(D, coeff, E, terms.other);
    // 5. no other term: the constant alone
    if (!result) {
        return {
            c, G_.zeros_like({0, coeff.shape()[0]}), G_.zeros_like({0, coeff.shape()[0]}), {}, id_};
    }
    // 6. the constant added
    return result->plus(c);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
