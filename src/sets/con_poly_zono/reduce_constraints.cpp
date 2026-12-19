// reduce_constraints - a constrained polynomial zonotope with fewer constraints
//
// The set is embedded in the polynomial zonotope of dimension n + m whose last m coordinates are
// -b + A x^EC (the constraints): an exact reduction removes a constraint by solving it for one
// monomial that divides monomials of the states and substituting it there (a constraint
// c x^e = rest gives x^e = rest / c). Among the candidates the monomial that destroys the fewest
// dependencies is taken; ties are broken by an estimate of the Hausdorff error of the removal [1].
// Without a number the exact reductions run until none is left; with a number, constraints are
// removed until that many remain, the substitution being dropped for monomials of degree above two.
//
// Syntax:
//           S = cPZ.reduce_constraints();
//           S = cPZ.reduce_constraints(nr_con);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope
//           nr_con - the number of constraints that may remain (at least 0); optional
//
// Outputs:
//           S - a constrained polynomial zonotope that contains cPZ
//
// Guarantee: outer
//
// See also: compact, rescale
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Constrained polynomial zonotopes", Acta Informatica, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/reduceConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Embedding ---------------------------------------------------------------------------------------

/// The embedding: a center of n + m rows, the generators as columns of that many entries, and their
/// exponents as columns of p entries.
struct Work {
    std::size_t n = 0;
    std::vector<double> c;
    std::vector<std::vector<double>> G;
    std::vector<std::vector<int>> E;
};

/// The generators of the removed monomial: the columns j of the states divisible by the monomial,
/// and how often it divides them.
struct Choice {
    std::size_t monomial = 0;
    std::vector<std::size_t> index;
    std::vector<int> expo;
    bool found = false;
    bool exact = false;
};

/// The largest number of generators kept by the substitution (the rest is reduced).
constexpr std::size_t kMaxGenerators = 1000;

/// The solution of the dense system M x = b by Gaussian elimination with partial pivoting.
std::vector<double> aux_solve(std::vector<std::vector<double>> M, std::vector<double> b) {
    // forward elimination with the largest pivot, then back substitution
    const std::size_t N = b.size();
    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        for (std::size_t r = k + 1; r < N; ++r) {
            if (std::abs(M[r][k]) > std::abs(M[pivot][k])) {
                pivot = r;
            }
        }
        std::swap(M[k], M[pivot]);
        std::swap(b[k], b[pivot]);
        for (std::size_t r = k + 1; r < N; ++r) {
            const double f = M[r][k] / M[k][k];
            for (std::size_t q = k; q < N; ++q) {
                M[r][q] -= f * M[k][q];
            }
            b[r] -= f * b[k];
        }
    }
    // back substitution
    std::vector<double> x(N, 0.0);
    for (std::size_t k = N; k-- > 0;) {
        double s = b[k];
        for (std::size_t q = k + 1; q < N; ++q) {
            s -= M[k][q] * x[q];
        }
        x[k] = s / M[k][k];
    }
    return x;
}

/// The embedding of the set: -b joins the center, A the generators below, EC the exponents.
Work aux_embed(const ConPolyZono &S) {
    // the states keep their rows, the constraints are rows below
    const std::size_t n = std::size_t(S.dim()), m = std::size_t(S.A().size(0));
    Work w;
    w.n = n;
    w.c = S.c().data();
    for (const double b : S.b().data()) {
        w.c.push_back(-b);
    }
    const std::vector<double> G = S.generators().data(), A = S.A().data();
    for (std::size_t j = 0; j < S.exponents().size(); ++j) {
        std::vector<double> col(n + m, 0.0);
        std::copy(G.begin() + std::ptrdiff_t(j * n), G.begin() + std::ptrdiff_t((j + 1) * n),
                  col.begin());
        w.G.push_back(col);
        w.E.push_back(S.exponents()[j]);
    }
    // the generators of the constraints
    const std::size_t q = S.constraints().exponents().size();
    for (std::size_t j = 0; j < q; ++j) {
        std::vector<double> col(n + m, 0.0);
        for (std::size_t r = 0; r < m; ++r) {
            col[n + r] = A[r * q + j];
        }
        w.G.push_back(col);
        w.E.push_back(S.constraints().exponents()[j]);
    }
    return w;
}

/// The embedding after the compaction of the polynomial zonotope: the factors are those of the
/// result, with the identifiers it keeps.
Work aux_compact(const Work &w, const Tensor &like, std::vector<int64_t> *ids, bool full = true) {
    const auto N = int64_t(w.c.size()), h = int64_t(w.G.size());
    std::vector<double> flat;
    for (const std::vector<double> &col : w.G) {
        flat.insert(flat.end(), col.begin(), col.end());
    }
    const std::size_t p = w.E.empty() ? 0 : w.E[0].size();
    std::vector<int64_t> id(p);
    std::iota(id.begin(), id.end(), int64_t(1));
    // the constructor merges equal exponents (as CORA's polyZonotope does), compact does the rest
    const PolyZonotope Z(Tensor::like(like, w.c, {N}), Tensor::like(like, flat, {h, N}),
                         Tensor::like(like, std::vector<double>{}, {0, N}), w.E, id);
    const PolyZonotope C = full ? Z.compact("all", machine_eps()) : Z;
    Work out;
    out.n = w.n;
    out.c = C.center().data();
    const std::vector<double> g = C.generators().data();
    for (std::size_t j = 0; j < C.exponents().size(); ++j) {
        out.G.emplace_back(g.begin() + std::ptrdiff_t(j * std::size_t(N)),
                           g.begin() + std::ptrdiff_t((j + 1) * std::size_t(N)));
        out.E.push_back(C.exponents()[j]);
    }
    *ids = C.ids();
    return out;
}


// Selection ---------------------------------------------------------------------------------------

/// The monomials of the constraint rows that divide monomials of the states, with the multiples.
Choice aux_candidates(const Work &w, std::size_t monomial) {
    // the factors of the monomial, then the generators of the states that it divides
    Choice c;
    c.monomial = monomial;
    std::vector<std::size_t> rows;
    for (std::size_t r = 0; r < w.E[monomial].size(); ++r) {
        if (w.E[monomial][r] > 0) {
            rows.push_back(r);
        }
    }
    if (rows.empty()) {
        return c;
    }
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        const bool states = std::any_of(w.G[j].begin(), w.G[j].begin() + std::ptrdiff_t(w.n),
                                        [](double g) { return g != 0.0; });
        if (!states ||
            !std::all_of(rows.begin(), rows.end(), [&](std::size_t r) { return w.E[j][r] > 0; })) {
            continue;
        }
        const double coeff = double(w.E[j][rows[0]]) / double(w.E[monomial][rows[0]]);
        if (std::floor(coeff) == coeff && std::all_of(rows.begin(), rows.end(), [&](std::size_t r) {
                return coeff * double(w.E[monomial][r]) == double(w.E[j][r]);
            })) {
            c.index.push_back(j);
            c.expo.push_back(int(coeff));
        }
    }
    // the generators that the monomial divides
    c.found = !c.index.empty();
    return c;
}

/// The dependencies that the removal of the monomial destroys: the squared generators that share a
/// factor with it and are not multiples of it.
double aux_destroyed(const Work &w, const Choice &c) {
    std::vector<std::size_t> rows;
    for (std::size_t r = 0; r < w.E[c.monomial].size(); ++r) {
        if (w.E[c.monomial][r] > 0) {
            rows.push_back(r);
        }
    }
    double val = 0.0;
    std::vector<bool> shared(w.G.size(), false);
    bool any_shared = false;
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        if (std::find(c.index.begin(), c.index.end(), j) != c.index.end()) {
            continue;
        }
        shared[j] =
            std::any_of(rows.begin(), rows.end(), [&](std::size_t r) { return w.E[j][r] > 0; });
        any_shared = any_shared || shared[j];
    }
    // one row: `any` selects the first other generator only
    bool first = true;
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        if (std::find(c.index.begin(), c.index.end(), j) != c.index.end()) {
            continue;
        }
        const bool take = rows.size() == 1 ? (any_shared && first) : shared[j];
        first = false;
        if (take) {
            for (const double g : w.G[j]) {
                val += g * g;
            }
        }
    }
    return val;
}


// Estimate ----------------------------------------------------------------------------------------

/// The interval enclosure: the linear parts of the zonotope enclosure (all-even monomials halved
/// into the center), as the matrices A (m, h), the generators G (n, h) and the offsets b (m).
struct Linear {
    std::vector<std::vector<double>> A, G;
    std::vector<double> b;
};

Linear aux_enclosure(const Work &w) {
    std::vector<double> c = w.c;
    Linear L;
    L.A.assign(w.c.size() - w.n, std::vector<double>(w.G.size(), 0.0));
    L.G.assign(w.n, std::vector<double>(w.G.size(), 0.0));
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        const bool even =
            std::all_of(w.E[j].begin(), w.E[j].end(), [](int e) { return e % 2 == 0; });
        for (std::size_t r = 0; r < w.c.size(); ++r) {
            const double g = even ? 0.5 * w.G[j][r] : w.G[j][r];
            c[r] += even ? 0.5 * w.G[j][r] : 0.0;
            (r < w.n ? L.G[r][j] : L.A[r - w.n][j]) = g;
        }
    }
    // the offsets of the constraints
    for (std::size_t r = w.n; r < c.size(); ++r) {
        L.b.push_back(-c[r]);
    }
    return L;
}

/// How far the value of each factor reaches outside [-1, 1] if its constraint were removed: one
/// pass of the contraction of the box by the constraints.
std::vector<double> aux_rescale(const Linear &L) {
    const std::size_t m = L.A.size(), h = m == 0 ? 0 : L.A[0].size();
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> elo(h, -1.0), ehi(h, 1.0), rlo(h, -inf), rhi(h, inf);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < h; ++j) {
            if (L.A[i][j] == 0.0 || std::abs(1.0 / L.A[i][j]) >= numerics::kLargeInverse) {
                continue;
            }
            // b - sum_{k != j} A_ik E_k: the interval of the constraint without the factor j
            double lo = L.b[i], hi = L.b[i];
            for (std::size_t k = 0; k < h; ++k) {
                if (k == j) {
                    continue;
                }
                const double a = L.A[i][k] * elo[k], b = L.A[i][k] * ehi[k];
                lo -= std::max(a, b);
                hi -= std::min(a, b);
            }
            const double f = 1.0 / L.A[i][j];
            const double dlo = std::min(f * lo, f * hi), dhi = std::max(f * lo, f * hi);
            const double nlo = std::max(rlo[j], dlo), nhi = std::min(rhi[j], dhi);
            if (nlo > nhi) {
                continue;
            }
            rlo[j] = nlo;
            rhi[j] = nhi;
            const double mlo = std::max(elo[j], rlo[j]), mhi = std::min(ehi[j], rhi[j]);
            if (mlo <= mhi) {
                elo[j] = mlo;
                ehi[j] = mhi;
            }
        }
    }
    // the radius of each factor beyond the box
    std::vector<double> r(h);
    for (std::size_t j = 0; j < h; ++j) {
        r[j] = std::max(0.0, std::max(std::abs(rlo[j]), std::abs(rhi[j])) - 1.0);
    }
    return r;
}

/// An estimate of the Hausdorff error of removing the factor i, from the linear system (A.8) of
/// [1].
double aux_hausdorff(const Linear &L, const std::vector<double> &r, std::size_t i) {
    // the matrix Q of the system (A.8), then its solve for the factor i
    const std::size_t m = L.A.size(), h = L.A[0].size(), N = h + m;
    std::vector<std::vector<double>> Q(N, std::vector<double>(N, 0.0));
    for (std::size_t a = 0; a < h; ++a) {
        for (std::size_t b = 0; b < h; ++b) {
            for (const std::vector<double> &row : L.G) {
                Q[a][b] += row[a] * row[b];
            }
        }
        Q[a][a] += 1.0;
        for (std::size_t k = 0; k < m; ++k) {
            Q[a][h + k] = L.A[k][a];
            Q[h + k][a] = L.A[k][a];
        }
    }
    std::vector<double> e(N, 0.0);
    e[i] = 1.0;
    const std::vector<double> v = aux_solve(Q, e);
    std::vector<std::vector<double>> C(N + 1, std::vector<double>(N + 1, 0.0));
    // the solution of the bordered system
    for (std::size_t a = 0; a < N; ++a) {
        C[a][a] = 1.0;
        C[a][N] = v[a];
    }
    C[N][i] = 1.0;
    std::vector<double> d(N + 1, 0.0);
    d[N] = r[i];
    const std::vector<double> x = aux_solve(C, d);
    double H = 0.0;
    for (const std::vector<double> &row : L.G) {
        double gx = 0.0;
        for (std::size_t a = 0; a < h; ++a) {
            gx += row[a] * x[a];
        }
        H += gx * gx;
    }
    for (std::size_t a = 0; a < h; ++a) {
        H += x[a] * x[a];
    }
    return H;
}

/// The candidate whose removal costs least; `exact` if it is exact (a factor that stays in the
/// box).
Choice aux_select(const Work &w, bool reduce_only) {
    std::vector<Choice> list;
    for (std::size_t i = 0; i < w.G.size(); ++i) {
        const bool constraint = std::any_of(w.G[i].begin() + std::ptrdiff_t(w.n), w.G[i].end(),
                                            [](double g) { return g != 0.0; });
        if (!constraint) {
            continue;
        }
        Choice c = aux_candidates(w, i);
        if (c.found) {
            list.push_back(c);
        }
    }
    if (list.empty()) {
        return {};
    }
    if (list.size() == 1 && !reduce_only) {
        list[0].exact = false;
        return list[0];
    }
    // the dependencies each removal destroys
    std::vector<double> val(list.size());
    std::transform(list.begin(), list.end(), val.begin(),
                   [&](const Choice &c) { return aux_destroyed(w, c); });
    std::vector<std::size_t> zero;
    for (std::size_t i = 0; i < val.size(); ++i) {
        if (val[i] == 0.0) {
            zero.push_back(i);
        }
    }
    if (zero.empty()) {
        std::vector<std::size_t> order(val.size());
        std::iota(order.begin(), order.end(), std::size_t(0));
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return val[a] != val[b] ? val[a] < val[b] : a < b;
        });
        return list[order[0]];
    }
    if (zero.size() == 1 && !reduce_only) {
        return list[zero[0]];
    }
    // the estimate of the error among the candidates that destroy nothing
    const Linear L = aux_enclosure(w);
    const std::vector<double> r = aux_rescale(L);
    std::size_t best = zero[0];
    double min_val = r[list[zero[0]].monomial];
    for (const std::size_t k : zero) {
        if (r[list[k].monomial] < min_val) {
            min_val = r[list[k].monomial];
            best = k;
        }
    }
    if (min_val != 0.0) {
        double least = std::numeric_limits<double>::infinity();
        for (const std::size_t k : zero) {
            const double H = aux_hausdorff(L, r, list[k].monomial);
            if (H < least) {
                least = H;
                best = k;
            }
        }
        list[best].exact = false;
    } else {
        list[best].exact = true;
    }
    return list[best];
}


// Substitution ------------------------------------------------------------------------------------

/// The polynomial x^e of the sum of the terms (coefficients and exponent columns).
std::pair<std::vector<double>, std::vector<std::vector<int>>>
aux_power(const std::vector<double> &g, const std::vector<std::vector<int>> &e, int power) {
    std::vector<double> G = g;
    std::vector<std::vector<int>> E = e;
    for (int k = 2; k <= power; ++k) {
        std::vector<double> Gt;
        std::vector<std::vector<int>> Et;
        for (std::size_t j = 0; j < G.size(); ++j) {
            for (std::size_t t = 0; t < g.size(); ++t) {
                Gt.push_back(G[j] * g[t]);
                std::vector<int> col = E[j];
                for (std::size_t r = 0; r < col.size(); ++r) {
                    col[r] += e[t][r];
                }
                Et.push_back(col);
            }
        }
        G = Gt;
        E = Et;
    }
    return {G, E};
}

/// Reduces the generators beyond the maximum: the smallest are boxed, and the box joins as new
/// factors.
std::vector<double> aux_trim(Work &w, std::vector<std::vector<int>> *econ_rows_to_pad) {
    // the length of every generator, the longest stay
    (void)econ_rows_to_pad;
    const std::size_t N = w.c.size();
    std::vector<double> d(N, 0.0);
    const std::size_t nr_gen = kMaxGenerators > N ? kMaxGenerators - N : 0;
    if (N == 0 || N >= kMaxGenerators || !(nr_gen < w.G.size())) {
        return d;
    }
    const std::size_t K = nr_gen > N ? nr_gen - N : 0;
    std::vector<double> len(w.G.size(), 0.0);
    std::vector<bool> even(w.G.size());
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        even[j] = std::all_of(w.E[j].begin(), w.E[j].end(), [](int e) { return e % 2 == 0; });
        for (const double g : w.G[j]) {
            const double s = even[j] ? 0.5 * g : g;
            len[j] += s * s;
        }
    }
    std::vector<std::size_t> order(w.G.size());
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return len[a] != len[b] ? len[a] > len[b] : a < b;
    });
    // the generators that are boxed
    std::vector<bool> drop(w.G.size(), false);
    for (std::size_t k = K; k < order.size(); ++k) {
        drop[order[k]] = true;
    }
    Work kept;
    kept.n = w.n;
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        if (!drop[j]) {
            kept.G.push_back(w.G[j]);
            kept.E.push_back(w.E[j]);
            continue;
        }
        for (std::size_t r = 0; r < N; ++r) {
            const double g = even[j] ? 0.5 * w.G[j][r] : w.G[j][r];
            w.c[r] += even[j] ? 0.5 * g : 0.0;
            d[r] += std::abs(g);
        }
    }
    w.G = kept.G;
    w.E = kept.E;
    return d;
}

/// Removes the constraint of the chosen monomial: solved for the monomial and substituted into the
/// generators of the states that it divides.
void aux_substitute(Work &w, const Choice &c) {
    const std::size_t N = w.c.size(), n = w.n, ind = c.monomial;
    // the constraint row of the largest coefficient
    std::size_t con = n;
    for (std::size_t r = n; r < N; ++r) {
        if (std::abs(w.G[ind][r]) > std::abs(w.G[ind][con])) {
            con = r;
        }
    }
    const double coeff = -1.0 / w.G[ind][con];
    // the solved constraint: x^e = coeff * (rest + constant)
    std::vector<double> Gcon;
    std::vector<std::vector<int>> Econ;
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        if (j != ind) {
            Gcon.push_back(coeff * w.G[j][con]);
            Econ.push_back(w.E[j]);
        }
    }
    Gcon.push_back(coeff * w.c[con]);
    Econ.emplace_back(w.E[0].size(), 0);
    // the constraint row leaves
    w.c.erase(w.c.begin() + std::ptrdiff_t(con));
    for (std::vector<double> &col : w.G) {
        col.erase(col.begin() + std::ptrdiff_t(con));
    }
    std::vector<std::size_t> nonzero;
    for (std::size_t r = 0; r < w.E[ind].size(); ++r) {
        if (w.E[ind][r] > 0) {
            nonzero.push_back(r);
        }
    }
    for (std::size_t i = 0; i < c.index.size(); ++i) {
        if (c.expo[i] > 2) {
            continue;
        }
        const auto [Gp, Ep] = aux_power(Gcon, Econ, c.expo[i]);
        // the generator times the polynomial
        const std::vector<double> col = w.G[c.index[i]];
        std::vector<int> e = w.E[c.index[i]];
        for (const std::size_t r : nonzero) {
            e[r] = 0;
        }
        for (std::size_t t = 0; t < Gp.size(); ++t) {
            std::vector<double> g(col.size());
            for (std::size_t r = 0; r < col.size(); ++r) {
                g[r] = col[r] * Gp[t];
            }
            std::vector<int> ex = e;
            for (std::size_t r = 0; r < ex.size(); ++r) {
                ex[r] += Ep[t][r];
            }
            w.G.push_back(g);
            w.E.push_back(ex);
        }
        std::fill(w.G[c.index[i]].begin(), w.G[c.index[i]].end(), 0.0);
        // too many generators: the smallest are boxed, the box joins as new factors
        const std::vector<double> d = aux_trim(w, nullptr);
        for (std::size_t r = 0; r < d.size(); ++r) {
            if (d[r] > 0.0) {
                std::vector<double> g(d.size(), 0.0);
                g[r] = d[r];
                for (std::vector<int> &ex : w.E) {
                    ex.push_back(0);
                }
                for (std::vector<int> &ex : Econ) {
                    ex.push_back(0);
                }
                std::vector<int> unit(w.E[0].size(), 0);
                unit.back() = 1;
                w.G.push_back(g);
                w.E.push_back(unit);
            }
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::reduce_constraints are wrong.
void aux_check_inputs(const std::optional<int64_t> &nr_con) {
    if (nr_con && *nr_con < 0) {
        CORA_FAIL(Error::wrong_value, "the number of constraints must be nonnegative");
    }
}

/// The set of the embedding: states above, the constraints below, with the generators of cPZ.
ConPolyZono aux_back(const Work &w, const std::vector<int64_t> &ids, const ConPolyZono &S) {
    // the states and the constraints are the rows above and below n
    const std::size_t n = w.n, N = w.c.size(), m = N - n;
    const Tensor &like = S.c();
    std::vector<double> c(w.c.begin(), w.c.begin() + std::ptrdiff_t(n)), b;
    for (std::size_t r = n; r < N; ++r) {
        b.push_back(-w.c[r]);
    }
    std::vector<double> G, A(m * w.G.size(), 0.0);
    for (std::size_t j = 0; j < w.G.size(); ++j) {
        G.insert(G.end(), w.G[j].begin(), w.G[j].begin() + std::ptrdiff_t(n));
        for (std::size_t r = 0; r < m; ++r) {
            A[r * w.G.size() + j] = w.G[j][n + r];
        }
    }
    // the constraint matrix and the generators
    const auto h = int64_t(w.G.size());
    if (m == 0) {
        return {
            PolyZonotope(Tensor::like(like, c, {int64_t(n)}),
                         Tensor::like(like, G, {h, int64_t(n)}), S.independent_generators(), w.E,
                         ids, detail::Verbatim{}),
            PolyLevelSet(like.zeros_like({0, 0}), like.zeros_like({0}), {}, int64_t(ids.size()))};
    }
    return {Tensor::like(like, c, {int64_t(n)}),
            Tensor::like(like, G, {h, int64_t(n)}),
            w.E,
            Tensor::like(like, A, {int64_t(m), h}),
            Tensor::like(like, b, {int64_t(m)}),
            w.E,
            S.independent_generators(),
            ids};
}


// Reduction ---------------------------------------------------------------------------------------

/// Removes constraints while that is wanted and possible, and compacts the result.
ConPolyZono aux_reduce(const ConPolyZono &S, const std::optional<int64_t> &nr_con) {
    const bool reduce_only = !nr_con.has_value();
    // the embedding in dimension n + m, merged
    std::vector<int64_t> ids(S.ids().size());
    std::iota(ids.begin(), ids.end(), int64_t(1));
    Work w = aux_compact(aux_embed(S), S.c(), &ids, false);
    // remove constraints while that is wanted and possible
    while (reduce_only || int64_t(w.c.size() - w.n) > *nr_con) {
        const Choice c = aux_select(w, reduce_only);
        if (!c.found || (reduce_only && !c.exact)) {
            break;
        }
        aux_substitute(w, c);
        w = aux_compact(w, S.c(), &ids);
    }
    return priv_compact_all(aux_back(w, ids, S), machine_eps());
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConPolyZono
ConPolyZono::reduce_constraints(const std::optional<int64_t> &nr_con) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(nr_con);
    }

    // 1. nothing to do without constraints, or with few enough
    if (A().size(0) == 0 || (nr_con.has_value() && A().size(0) <= *nr_con)) {
        return *this;
    }
    // 2. the constraints removed one by one, the result compacted
    return aux_reduce(*this, nr_con);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
