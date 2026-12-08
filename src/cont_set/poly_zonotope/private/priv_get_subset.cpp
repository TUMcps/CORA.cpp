// priv_get_subset - the substitution of a factor in a block of generators, and block exponents
//
// Factor k becomes cen + rad x_k in every column: (cen + rad x)^e = sum_j C(e, j) cen^(e-j) rad^j
// x^j, one column per j = 0, ..., max_e (a term with j > e is zero), the generator times
// C(e, j) cen^(e-j), then times rad^j. The powers are repeated products, no
// column is merged or dropped. Used for the generators and the constraint rows of ConPolyZono.
//
// Syntax:
//           ExpandedColumns x = priv_get_subset_expand(G, E, k, cen, rad);
//           Exponents E = priv_block_exponents(E1, p1, E2, p2);
//
// See also: priv.h, get_subset.cpp

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean's PolyZonotope.getSubset, the binomial terms kept apart

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// a^k by repeated products from 1, rounded at nearest.
double aux_power(double a, int k) {
    double r = 1.0;
    for (int t = 0; t < k; ++t) {
        r = a * r;
    }
    return r;
}

/// The binomial coefficient C(e, j), 0 for j > e, exact for the exponents of a set.
double aux_choose(int e, int j) {
    if (j > e) {
        return 0.0;
    }
    double r = 1.0;
    for (int t = 1; t <= j; ++t) {
        r = r * double(e - j + t) / double(t);
    }
    return r;
}

/// The largest exponent of factor k in the columns of E.
int aux_max_exponent(const Exponents &E, std::size_t k) {
    int e_max = 0;
    for (const std::vector<int> &col : E) {
        e_max = std::max(e_max, col[k]);
    }
    return e_max;
}

/// Writes the w columns of the binomial terms of column i into out (the generators, n values per
/// column) and Ex (the exponents): the factor k of column i is cen + rad x_k.
void aux_expand_column(const std::vector<double> &g, const Exponents &E, std::size_t k, double cen,
                       double rad, int64_t i, int64_t n, int64_t w, std::vector<double> &out,
                       Exponents &Ex) {
    const int e = E[std::size_t(i)][k];
    for (int j = 0; j < w; ++j) {
        // the coefficient C(e, j) cen^(e-j), then times rad^j, then times the generator
        const double f = aux_choose(e, j) * aux_power(cen, std::max(e - j, 0)) * aux_power(rad, j);
        const int64_t col = i * w + j;
        for (int64_t r = 0; r < n; ++r) {
            out[std::size_t(col * n + r)] = f * g[std::size_t(i * n + r)] + 0.0;
        }
        Ex.push_back(E[std::size_t(i)]);
        Ex.back()[k] = j;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ExpandedColumns priv_get_subset_expand(const Tensor &G, const Exponents &E, std::size_t k,
                                       double cen, double rad) {
    // 1. the numbers of columns and of coordinates
    const int64_t h = int64_t(E.size()), n = G.shape()[1];
    // 2. the number of columns each column becomes: one per power 0, ..., e_max of the factor
    const int64_t w = aux_max_exponent(E, k) + 1;
    // 3. the generator values
    const std::vector<double> g = G.data();
    // 4. the new generators and exponents, with room for all of them
    std::vector<double> out(std::size_t(h * w * n));
    Exponents Ex;
    Ex.reserve(std::size_t(h * w));
    // 5. column i becomes the w columns of its binomial terms
    for (int64_t i = 0; i < h; ++i) {
        aux_expand_column(g, E, k, cen, rad, i, n, w, out, Ex);
    }
    // 6. the generators as a tensor, and the exponents
    return {Tensor::like(G, out, {h * w, n}), std::move(Ex)};
}

Exponents priv_block_exponents(const Exponents &E1, int64_t p1, const Exponents &E2, int64_t p2) {
    // 1. the columns, with room for both blocks
    Exponents out;
    out.reserve(E1.size() + E2.size());
    // 2. the first block's columns, zero on the second block's factors
    for (const std::vector<int> &col : E1) {
        out.push_back(col);
        out.back().resize(std::size_t(p1 + p2), 0);
    }
    // 3. the second block's, zero on the first's
    for (const std::vector<int> &col : E2) {
        std::vector<int> e(std::size_t(p1), 0);
        e.insert(e.end(), col.begin(), col.end());
        out.push_back(std::move(e));
    }
    // 4. the exponents of both blocks
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
