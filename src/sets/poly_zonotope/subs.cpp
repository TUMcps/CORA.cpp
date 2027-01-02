// subs - the factors of a polynomial zonotope replaced by polynomials
//
// The factor ids[k] becomes the k-th coordinate of inner, a polynomial in the factors of inner.
// Every dependent generator is multiplied out over the powers of these polynomials: the powers and
// the product over the factors are built term by term (the first factor the slower index, equal
// exponents not merged), each term scales the generator once, and equal exponents merge only in the
// result. Factors of inner that also belong to the set are the same factors. The set is the same as
// that of a shortcut for single monomials with merged terms, the rounding differs
// (docs/cora-differences.md). A set without dependent generators is returned as it is.
//
// Syntax:
//           S = pZ.subs(inner);
//           S = pZ.subs(inner, ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           inner - a polynomial zonotope without independent generators, with one coordinate per
//             identifier in ids (Error::wrong_value otherwise)
//           ids - the identifiers of pZ that are replaced; optional, default: all of them, in order
//
// Outputs:
//           S - the set over the remaining factors of pZ followed by the factors of inner that pZ
//             did not have
//
// See also: resolve, get_subset

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/subs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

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
// The polynomials ---------------------------------------------------------------------------------

/// A polynomial in the factors of inner: a coefficient per term (m, 1) and the exponents of each.
struct Poly {
    Tensor coef;
    Exponents E;
};


// The product -------------------------------------------------------------------------------------

/// The product of two polynomials: one term per pair, those of a the slower, with the products of
/// the coefficients and the sums of the exponents; equal exponents are not merged.
Poly aux_multiply(const Poly &a, const Poly &b) {
    const std::size_t m1 = a.E.size(), m2 = b.E.size();
    Exponents E;
    for (std::size_t j1 = 0; j1 < m1; ++j1) {
        for (std::size_t j2 = 0; j2 < m2; ++j2) {
            std::vector<int> col = a.E[j1];
            for (std::size_t i = 0; i < col.size(); ++i) {
                col[i] += b.E[j2][i];
            }
            E.push_back(std::move(col));
        }
    }
    return {a.coef.multiply(b.coef.matrix_transpose()).reshape({int64_t(m1 * m2), 1}),
            std::move(E)};
}


// The steps ---------------------------------------------------------------------------------------

/// The factors that stay, the factors of inner that are new, and the union of both.
struct Factors {
    std::vector<int64_t> idr, id;
};

/// The factors of the result: those of the set that are not substituted, then the new ones of
/// inner.
Factors aux_factors(const std::vector<int64_t> &id_, const std::vector<int64_t> &idu,
                    const PolyZonotope &inner) {
    Factors f;
    std::vector<int64_t> idp;
    for (const int64_t v : id_) {
        if (std::find(idu.begin(), idu.end(), v) == idu.end()) {
            f.idr.push_back(v);
        }
    }
    for (const int64_t v : inner.ids()) {
        if (priv_find_id(f.idr, v) < 0) {
            idp.push_back(v);
        }
    }
    f.id = f.idr;
    f.id.insert(f.id.end(), idp.begin(), idp.end());
    return f;
}

/// The powers of the polynomial of each substituted factor (constant term, then the terms of
/// inner), up to the largest exponent of a substituted factor in E.
std::vector<std::vector<Poly>> aux_powers(const Exponents &E, const std::vector<int64_t> &id_,
                                          const std::vector<int64_t> &idu,
                                          const PolyZonotope &inner) {
    const std::size_t pin = inner.ids().size();
    const int64_t nu = inner.dim();
    std::vector<std::vector<Poly>> powers(static_cast<std::size_t>(nu));
    int d = 0;
    for (const int64_t u : idu) {
        const std::size_t at = std::size_t(priv_find_id(id_, u));
        for (const std::vector<int> &col : E) {
            d = std::max(d, col[at]);
        }
    }
    // the polynomial of the factor k, and its powers
    for (int64_t k = 0; k < nu; ++k) {
        const Tensor row = inner.generators().slice(-1, k, k + 1);
        Exponents Ek = {std::vector<int>(pin, 0)};
        Ek.insert(Ek.end(), inner.exponents().begin(), inner.exponents().end());
        const Poly p{Tensor::concat({inner.center().slice(-1, k, k + 1).reshape({1, 1}), row}, -2),
                     std::move(Ek)};
        powers[std::size_t(k)].push_back({row.ones_like({1, 1}), {std::vector<int>(pin, 0)}});
        powers[std::size_t(k)].push_back(p);
        for (int e = 2; e <= d; ++e) {
            powers[std::size_t(k)].push_back(aux_multiply(p, powers[std::size_t(k)].back()));
        }
    }
    return powers;
}

/// The generators of the substituted set, per term, and the exponents of the terms.
struct Terms {
    std::vector<Tensor> parts;
    Exponents E;
};

/// Each generator: the product of the powers, scaled by the generator, and its exponents over the
/// remaining factors and those of the inner set.
Terms aux_terms(const PolyZonotope &self, const std::vector<int64_t> &id_,
                const std::vector<int64_t> &idu, const Factors &f, const PolyZonotope &inner,
                const std::vector<std::vector<Poly>> &powers) {
    const Exponents &E_ = self.exponents();
    const std::size_t pin = inner.ids().size();
    Terms t;
    for (std::size_t j = 0; j < E_.size(); ++j) {
        Poly product = powers[0][std::size_t(E_[j][std::size_t(priv_find_id(id_, idu[0]))])];
        for (std::size_t k = 1; k < idu.size(); ++k) {
            product = aux_multiply(
                product, powers[k][std::size_t(E_[j][std::size_t(priv_find_id(id_, idu[k]))])]);
        }
        t.parts.push_back(
            product.coef.multiply(self.generators().slice(-2, int64_t(j), int64_t(j) + 1)));
        // the exponents of each term over the remaining factors and those of the inner set
        for (const std::vector<int> &term : product.E) {
            std::vector<int> col(f.id.size(), 0);
            for (std::size_t i = 0; i < f.idr.size(); ++i) {
                col[i] = E_[j][std::size_t(priv_find_id(id_, f.idr[i]))];
            }
            for (std::size_t i = 0; i < pin; ++i) {
                col[std::size_t(priv_find_id(f.id, inner.ids()[i]))] += term[i];
            }
            t.E.push_back(std::move(col));
        }
    }
    return t;
}

/// Equal exponents merge, the constants join the center.
PolyZonotope aux_merge_and_fold(const PolyZonotope &self, const Terms &t, std::vector<int64_t> id) {
    MergedColumns merged = priv_merge_columns(Tensor::concat(t.parts, -2), t.E);
    const PolyZonotope folded = priv_fold_constants(
        PolyZonotope(self.center(), std::move(merged.G), self.independent_generators(),
                     std::move(merged.E), id, detail::Verbatim{}));
    return {folded.center(),    folded.generators(), self.independent_generators(),
            folded.exponents(), std::move(id),       detail::Verbatim{}};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::subs are wrong.
void aux_check_inputs(const std::vector<int64_t> &idu, int64_t nu, const std::vector<int64_t> &id,
                      const PolyZonotope &inner) {
    if (!(int64_t(idu.size()) == nu && std::all_of(idu.begin(), idu.end(), [&](int64_t v) {
              return priv_find_id(id, v) >= 0;
          }))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the number of coordinates of inner must match the "
                              "number of factors ids"));
    }
    if (!(inner.independent_generators().shape()[0] == 0 ||
          inner.independent_generators().abs().max().item() == 0.0)) {
        CORA_FAIL(Error::wrong_value, std::string("inner must not have independent generators"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::subs(const PolyZonotope &inner,
                                const std::optional<std::vector<int64_t>> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(ids ? *ids : id_, inner.dim(), id_, inner);
    }

    // 1. the factors that are substituted
    const std::vector<int64_t> idu = ids ? *ids : id_;
    // 2. nothing to do without dependent generators
    if (num_dependent() == 0) {
        return *this;
    }

    // 3. the factors that stay and those of inner that are new, then the union of both
    const Factors f = aux_factors(id_, idu, inner);

    // 4. the polynomial of each substituted factor: constant term, then the terms of inner
    const std::vector<std::vector<Poly>> powers = aux_powers(E_, id_, idu, inner);

    // 5. each generator: the product of the powers, scaled by the generator, and its exponents
    Terms terms = aux_terms(*this, id_, idu, f, inner, powers);

    // 6. equal exponents merge, the constants join the center
    return with_shape_of(aux_merge_and_fold(*this, terms, f.id), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
