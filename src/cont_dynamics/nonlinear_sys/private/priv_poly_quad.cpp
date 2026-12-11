// priv_poly_quad - the quadratic maps of poly-adaptive
//
// The quadratic map of a polynomial zonotope is the bilinear map of the set with itself after
// absorbing the independent generators: all (h + 1)^2 products of the columns [c G] of the set,
// each pair (i, j) apart (no merge of the pairs (i, j) and (j, i)), at the exponent column E_i +
// E_j, and each product the rounded dot product of column i with Q times column j. The mixed map
// pairs two sets over disjoint factors the same way, reading the first against the second. The
// second-order error of a window is the zonotope of the three products with the difference: an
// all-even column keeps half of itself and shifts the other half into the center, a constant
// column moves whole into the center. Structurally zero columns (the n generators that absorbing
// adds for an empty error box, the pairs of a mixed product with a zero block) are left out; they
// rank first and are boxed at radius 0 in every reduction after, so nothing downstream reads them.
//
// Syntax:
//           PolyZonotope P = priv_poly_quad_map(Z, Q);
//           SecondOrder S = priv_second_order_error(Zdelta, Zdiff, Q);
//
// Inputs:
//           Z - the polynomial zonotope
//           Zdelta - the start set
//           Zdiff - the differences to the start set
//           Q - the half Hessians, one matrix (d, d) per component
//
// Outputs:
//           P - the image of Z
//           S - the generators and the center shift of the second-order error
//
// See also: priv_abstrerr_poly_adaptive.cpp, quad_map.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cont_dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

// The products ------------------------------------------------------------------------------------

namespace {

/// The center c (d) and the generator rows G (N, d) of a set as vectors: the center first.
std::vector<Vec> aux_columns(const Tensor &c, const Tensor &G) {
    const int64_t d = c.shape()[0], N = G.shape()[0];
    const Vec cv = c.data(), gv = G.data();
    std::vector<Vec> out(std::size_t(N + 1));
    out[0] = cv;
    for (int64_t j = 0; j < N; ++j) {
        out[std::size_t(j + 1)].assign(gv.begin() + std::ptrdiff_t(j * d),
                                       gv.begin() + std::ptrdiff_t((j + 1) * d));
    }
    return out;
}


// The columns -------------------------------------------------------------------------------------

/// Columns of m entries each, side by side in one array (the column c is at data[c * m]).
struct Columns {
    std::size_t m = 0;
    Vec data;

    std::size_t size() const { return m == 0 ? 0 : data.size() / m; }
    const double *col(std::size_t c) const { return data.data() + c * m; }
    void push_back(const double *v, double scale = 1.0) {
        for (std::size_t k = 0; k < m; ++k) {
            data.push_back(scale == 1.0 ? v[k] : scale * v[k]);
        }
    }
};

/// Q applied to every column of B, row by row (every dot product from the last term to the first),
/// for each of the m matrices: the entry (b, k, r) of the result is (Q_k b)_r, at (b * m + k) * d +
/// r.
Vec aux_apply(const std::vector<Vec> &Q, int64_t d, const std::vector<Vec> &B) {
    const auto dd = static_cast<std::size_t>(d);
    Vec out(B.size() * Q.size() * dd);
    std::size_t at = 0;
    for (const Vec &b : B) {
        for (const Vec &Qk : Q) {
            for (std::size_t r = 0; r < dd; ++r) {
                double sum = 0;
                for (std::size_t c = dd; c-- > 0;) {
                    sum = Qk[r * dd + c] * b[c] + sum;
                }
                out[at++] = sum;
            }
        }
    }
    return out;
}

std::vector<Vec> aux_matrices(const std::vector<Tensor> &Q) {
    std::vector<Vec> out;
    out.reserve(Q.size());
    for (const Tensor &Qk : Q) {
        out.push_back(Qk.data());
    }
    return out;
}

/// The products of the columns a_i (rows) against b_j (columns), all pairs i-major, as columns of m
/// entries: a' (Q_k b) from the last term to the first; four columns b run side by side, each dot
/// product keeping its own order.
Columns aux_products(const std::vector<Vec> &Q, int64_t d, const std::vector<Vec> &A,
                     const std::vector<Vec> &B) {
    const auto dd = static_cast<std::size_t>(d), m = Q.size();
    const Vec w = aux_apply(Q, d, B);
    Columns out;
    out.m = m;
    out.data.resize(A.size() * B.size() * m);
    double *at = out.data.data();
    // the vector (Q_k b) of the column b
    const auto wk = [&](std::size_t b, std::size_t k) { return w.data() + (b * m + k) * dd; };
    for (const Vec &a : A) {
        // four columns b at a time, then the rest
        std::size_t b = 0;
        for (; b + 4 <= B.size(); b += 4) {
            for (std::size_t k = 0; k < m; ++k) {
                const double *w0 = wk(b, k), *w1 = wk(b + 1, k), *w2 = wk(b + 2, k),
                             *w3 = wk(b + 3, k);
                // four dot products, each from the last term to the first
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (std::size_t r = dd; r-- > 0;) {
                    s0 = a[r] * w0[r] + s0;
                    s1 = a[r] * w1[r] + s1;
                    s2 = a[r] * w2[r] + s2;
                    s3 = a[r] * w3[r] + s3;
                }
                at[(b + 0) * m + k] = s0;
                at[(b + 1) * m + k] = s1;
                at[(b + 2) * m + k] = s2;
                at[(b + 3) * m + k] = s3;
            }
        }
        // the remaining columns, one at a time
        for (; b < B.size(); ++b) {
            for (std::size_t k = 0; k < m; ++k) {
                const double *wb = wk(b, k);
                double sum = 0;
                for (std::size_t r = dd; r-- > 0;) {
                    sum = a[r] * wb[r] + sum;
                }
                at[b * m + k] = sum;
            }
        }
        at += B.size() * m;
    }
    return out;
}

/// The columns as generator rows (K, m).
Tensor aux_matrix(const Tensor &like, const Columns &cols) {
    const auto m = int64_t(cols.m), K = int64_t(cols.size());
    if (K == 0) {
        return like.zeros_like({0, m});
    }
    return Tensor::like(like, cols.data, {K, m});
}


/// The exponent columns of the pairs in the order of the products: the two added, the center's
/// being zero.
Exponents aux_pair_exponents(const PolyZonotope &A) {
    Exponents Eext = A.exponents();
    Eext.insert(Eext.begin(), std::vector<int>(A.ids().size(), 0));
    Exponents E;
    for (const std::vector<int> &ei : Eext) {
        for (const std::vector<int> &ej : Eext) {
            std::vector<int> col = ei;
            for (std::size_t k = 0; k < col.size(); ++k) {
                col[k] += ej[k];
            }
            E.push_back(std::move(col));
        }
    }
    return E;
}

/// The generators kept whole, in column order, and the shifts into the center.
struct ErrorColumns {
    explicit ErrorColumns(std::size_t m) { gens.m = m; }
    Columns gens;
    std::vector<Vec> shift;
};

/// The two mixed products: every column is odd except the constant one.
void aux_mixed_products(ErrorColumns &out, const std::vector<Vec> &Qv, int64_t d,
                        const std::vector<Vec> &cd, const std::vector<Vec> &cf) {
    const std::size_t m = out.gens.m;
    for (int side = 0; side < 2; ++side) {
        const Columns prod = side == 0 ? aux_products(Qv, d, cd, cf) : aux_products(Qv, d, cf, cd);
        out.shift.emplace_back(prod.col(0), prod.col(0) + m);
        for (std::size_t l = 1; l < prod.size(); ++l) {
            out.gens.push_back(prod.col(l));
        }
    }
}

/// The quadratic map of the difference: the squares keep half, the constant moves whole.
void aux_square_products(ErrorColumns &out, const std::vector<Vec> &Qv, int64_t d,
                         const std::vector<Vec> &cf) {
    const std::size_t m = out.gens.m;
    const Columns prod = aux_products(Qv, d, cf, cf);
    const std::size_t N = cf.size();
    out.shift.emplace_back(prod.col(0), prod.col(0) + m);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            if (i == 0 && j == 0) {
                continue;
            }
            const double *col = prod.col(i * N + j);
            if (i == j) {
                Vec half(col, col + m);
                for (double &v : half) {
                    v = 0.5 * v;
                }
                out.gens.push_back(half.data());
                out.shift.push_back(std::move(half));
            } else {
                out.gens.push_back(col);
            }
        }
    }
}

/// The shifts added, from the last column to the first.
Vec aux_shift_sum(const std::vector<Vec> &shift, std::size_t m) {
    Vec s(m, 0.0);
    for (std::size_t l = shift.size(); l-- > 0;) {
        for (std::size_t i = 0; i < s.size(); ++i) {
            s[i] = shift[l][i] + s[i];
        }
    }
    return s;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The quadratic maps ------------------------------------------------------------------------------

PolyZonotope priv_poly_quad_map(const PolyZonotope &Z, const std::vector<Tensor> &Q) {
    // 1. the number of states and of components
    const int64_t d = Z.dim(), m = int64_t(Q.size());
    // 2. the set with its independent generators made dependent
    const PolyZonotope A = priv_absorb_independent(Z);
    // 3. the products of its columns
    const std::vector<Vec> cols = aux_columns(A.center(), A.generators());
    const Columns prod = aux_products(aux_matrices(Q), d, cols, cols);
    // 4. the exponent column of every pair
    Exponents E = aux_pair_exponents(A);
    // 5. the image: center 0, no independent generators
    const Tensor &like = Z.center();
    return {like.zeros_like({m}),
            aux_matrix(like, prod),
            like.zeros_like({0, m}),
            std::move(E),
            A.ids(),
            sets::detail::Verbatim{}};
}


// The second-order error --------------------------------------------------------------------------

SecondOrder priv_second_order_error(const Zonotope &Zdelta, const Zonotope &Zdiff,
                                    const std::vector<Tensor> &Q) {
    // 1. the number of states and of components, and the matrices on the host
    const int64_t d = Zdelta.dim(), m = int64_t(Q.size());
    const std::vector<Vec> Qv = aux_matrices(Q);
    // 2. the columns of the start set and of the differences
    const std::vector<Vec> cd = aux_columns(Zdelta.center(), Zdelta.generators());
    const std::vector<Vec> cf = aux_columns(Zdiff.center(), Zdiff.generators());
    // 3. the generators and the shifts
    ErrorColumns cols{std::size_t(m)};
    // 4. the two mixed products
    aux_mixed_products(cols, Qv, d, cd, cf);
    // 5. the quadratic map of the difference
    aux_square_products(cols, Qv, d, cf);
    // 6. the generators, and the shifts into the center from the last column to the first
    return {aux_matrix(Zdelta.center(), cols.gens), aux_shift_sum(cols.shift, std::size_t(m))};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
