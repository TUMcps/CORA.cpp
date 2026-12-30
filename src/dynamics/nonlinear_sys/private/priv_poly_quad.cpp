// priv_poly_quad - the quadratic maps of poly-adaptive
//
// The quadratic map of a polynomial zonotope is the bilinear map of the set with itself after
// absorbing the independent generators: all (h + 1)^2 products of the columns [c G] of the set,
// each pair (i, j) apart, at the exponent column E_i + E_j (the pairs (i, j) and (j, i) are not
// merged). The static error of a step takes it. The dynamic error takes the sum of three
// quadratic maps of zonotopes [1]: the start set with the difference, the difference with the
// start set and the difference with itself, each dot product summed on the host from the last
// term to the first (Zonotope::quad_map sums as the backend does, off by the rounding on eigen).
//
// Syntax:
//           PolyZonotope P = priv_poly_quad_map(Z, Q, above);
//           Zonotope S = priv_second_order_error(Zdelta, Zdiff, Q);
//
// Inputs:
//           Z - the polynomial zonotope
//           Zdelta - the start set
//           Zdiff - the differences to the start set
//           Q - the half Hessians, one matrix (d, d) per component
//           above - the absorbed factors get identifiers above this one (0: above those of Z)
//
// Outputs:
//           P - the image of Z
//           S - the second-order error
//
// See also: priv_abstrerr_poly_adaptive.cpp, quad_map.cpp
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Sparse polynomial zonotopes: a novel set representation for
//        reachability analysis", IEEE TAC, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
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
    // more products than any memory holds in good time: the sets have exploded
    if (double(A.size()) * double(B.size()) * double(m) > 2e8) {
        CORA_FAIL(Error::reach_set_explosion,
                  "a quadratic map of " + std::to_string(A.size()) + " times " +
                      std::to_string(B.size()) +
                      " generators; the reachable set has exploded, take a shorter t_final");
    }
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


// The second-order error --------------------------------------------------------------------------

/// The transposes of the matrices: the dot product a' (Q' b) of aux_products is then (b' Q) a,
/// the inner sum over b and the outer one over a.
std::vector<Vec> aux_transposed(const std::vector<Vec> &Q, std::size_t d) {
    std::vector<Vec> out;
    out.reserve(Q.size());
    for (const Vec &Qk : Q) {
        Vec T(Qk.size());
        for (std::size_t r = 0; r < d; ++r) {
            for (std::size_t c = 0; c < d; ++c) {
                T[r * d + c] = Qk[c * d + r];
            }
        }
        out.push_back(std::move(T));
    }
    return out;
}

/// A center and generators on the host, one generator of m entries after the other.
struct HostZonotope {
    Vec c;
    Columns G;
};

/// The products x_a' Q x2_b of the columns of two sets in column-major order (b outer): the
/// first one is the center, the others the generators.
HostZonotope aux_mixed_map(const std::vector<Vec> &Qt, int64_t d, const std::vector<Vec> &A,
                           const std::vector<Vec> &B) {
    const Columns prod = aux_products(Qt, d, B, A);
    HostZonotope out{Vec(prod.col(0), prod.col(0) + prod.m), Columns{prod.m, {}}};
    out.G.data.assign(prod.data.begin() + std::ptrdiff_t(prod.m), prod.data.end());
    return out;
}

/// The quadratic map of one set: the center M_00 + the halved squares, the halved squares as
/// generators, then M_rj + M_jr down the columns j of the strict lower triangle.
HostZonotope aux_single_map(const std::vector<Vec> &Qt, int64_t d, const std::vector<Vec> &A) {
    const Columns prod = aux_products(Qt, d, A, A);
    const std::size_t N = A.size(), m = prod.m;
    const auto M = [&](std::size_t a, std::size_t b) { return prod.col(b * N + a); };
    HostZonotope out{Vec(m), Columns{m, {}}};
    for (std::size_t k = 0; k < m; ++k) {
        double squares = 0;
        for (std::size_t s = N; s-- > 1;) {
            squares = 0.5 * M(s, s)[k] + squares;
        }
        out.c[k] = M(0, 0)[k] + squares;
    }
    for (std::size_t s = 1; s < N; ++s) {
        out.G.push_back(M(s, s), 0.5);
    }
    for (std::size_t j = 0; j + 1 < N; ++j) {
        for (std::size_t r = j + 1; r < N; ++r) {
            for (std::size_t k = 0; k < m; ++k) {
                out.G.data.push_back(M(r, j)[k] + M(j, r)[k]);
            }
        }
    }
    return out;
}

/// The number of the matrices with a nonzero entry.
std::size_t aux_used(const std::vector<Vec> &Q) {
    return std::size_t(std::count_if(Q.begin(), Q.end(), [](const Vec &Qk) {
        return std::any_of(Qk.begin(), Qk.end(), [](double v) { return v != 0; });
    }));
}

/// The last step of a quadratic map: the box of the generators as one (at most one matrix and
/// one row nonzero), else the zero generators dropped.
Zonotope aux_filtered(const Tensor &like, const HostZonotope &Z, std::size_t used) {
    const std::size_t m = Z.G.m, h = Z.G.size();
    Vec box(m, 0.0);
    std::size_t rows = 0;
    for (std::size_t k = 0; k < m; ++k) {
        for (std::size_t j = h; j-- > 0;) {
            box[k] = std::abs(Z.G.col(j)[k]) + box[k];
        }
        rows += box[k] != 0 ? 1 : 0;
    }
    Columns kept{m, {}};
    if (used <= 1 && rows <= 1) {
        kept.push_back(box.data());
    } else {
        for (std::size_t j = 0; j < h; ++j) {
            const double *col = Z.G.col(j);
            if (std::any_of(col, col + m, [](double v) { return v != 0; })) {
                kept.push_back(col);
            }
        }
    }
    return {Tensor::like(like, Z.c, {int64_t(m)}), aux_matrix(like, kept)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The quadratic maps ------------------------------------------------------------------------------

PolyZonotope priv_poly_quad_map(const PolyZonotope &Z, const std::vector<Tensor> &Q,
                                int64_t above) {
    // 1. the number of states and of components
    const int64_t d = Z.dim(), m = int64_t(Q.size());
    // 2. the set with its independent generators made dependent
    const PolyZonotope A = priv_absorb_independent(Z, above);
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

Zonotope priv_second_order_error(const Zonotope &Zdelta, const Zonotope &Zdiff,
                                 const std::vector<Tensor> &Q) {
    // 1. the number of states, and the matrices transposed on the host
    const int64_t d = Zdelta.dim();
    const std::vector<Vec> Qv = aux_matrices(Q), Qt = aux_transposed(Qv, std::size_t(d));
    // 2. the columns of the start set and of the differences
    const std::vector<Vec> cd = aux_columns(Zdelta.center(), Zdelta.generators());
    const std::vector<Vec> cf = aux_columns(Zdiff.center(), Zdiff.generators());
    // 3. the number of matrices with a nonzero entry, for the filter
    const Tensor &like = Zdelta.center();
    const std::size_t used = aux_used(Qv);
    // 4. the three products with a difference, each filtered
    const Zonotope first = aux_filtered(like, aux_mixed_map(Qt, d, cd, cf), used);
    const Zonotope second = aux_filtered(like, aux_mixed_map(Qt, d, cf, cd), used);
    const Zonotope third = aux_filtered(like, aux_single_map(Qt, d, cf), used);
    // 5. their sum
    return (first + second) + third;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
