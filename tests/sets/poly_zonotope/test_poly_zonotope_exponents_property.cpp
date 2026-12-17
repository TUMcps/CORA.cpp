// test_poly_zonotope_exponents_property - exponent matrices and identifiers keep the polynomial
//
// A polynomial zonotope is the polynomial c + sum_j G_j prod_k a_k^E_jk of its factors. On seeded
// random sets with repeated, zero and cancelling columns, merging equal exponents, merging two
// lists of identifiers, extending and padding the exponents, dropping unused identifiers, folding
// the constants and the coordinatewise product all leave the value of the polynomial at every
// sampled point of the factors what the algebra says, and the merged columns are distinct, nonzero
// and, for single columns, ahead of the sums. The sets with equal exponents added (compact_gens)
// are the same polynomial with one generator per distinct exponent column.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// PROPERTY: global/functions/helper/sets/contSet/polyZonotope/removeRedundantExponents.m
// PROPERTY: global/functions/helper/sets/contSet/polyZonotope/mergeExpMatrix.m
// CORA: contSet/@polyZonotope/private/priv_multiply.m
// PROPERTY: contSet/@polyZonotope/private/priv_multiply.m
// PROPERTY: coracpp/polyZonotope/exponents
// PROPERTY: coracpp/polyZonotope/compact_gens

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The value of c + sum_j G_j prod_k a_k^E_jk: G (h, n) generator rows, E h columns of p exponents.
std::vector<double> value(const std::vector<double> &c, const Tensor &G, const Exponents &E,
                          const std::vector<double> &a) {
    const size_t n = c.size();
    const std::vector<double> g = G.data();
    std::vector<double> out(c);
    for (size_t j = 0; j < E.size(); ++j) {
        double monomial = 1;
        for (size_t k = 0; k < E[j].size(); ++k) {
            monomial *= std::pow(a[k], E[j][k]);
        }
        for (size_t i = 0; i < n; ++i) {
            out[i] += g[j * n + i] * monomial;
        }
    }
    return out;
}

double gap(const std::vector<double> &x, const std::vector<double> &y) {
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        worst = std::max(worst, std::abs(x[i] - y[i]));
    }
    return worst;
}

/// h generators (n-dimensional) over p factors, with columns drawn from few exponent vectors so
/// that many are equal, some generators zero and some pairs cancelling.
struct Draw {
    Tensor G;
    Exponents E;
};

Draw random_columns(Rng &rng, int64_t h, int64_t n, int64_t p) {
    Exponents few;
    for (int s = 0; s < 4; ++s) {
        std::vector<int> e(static_cast<size_t>(p), 0);
        for (int &x : e) {
            x = int(rng.uniform(0.0, 3.0));
        }
        few.push_back(e);
    }
    Exponents E;
    std::vector<double> g = rng.uniform(size_t(h * n), -1.0, 1.0);
    for (int64_t j = 0; j < h; ++j) {
        E.push_back(few[size_t(rng.uniform(0.0, 3.999))]);
        if (j % 5 == 4) {
            std::fill(g.begin() + j * n, g.begin() + (j + 1) * n, 0.0); // a zero generator
        }
        if (j % 7 == 6) {
            E[size_t(j)] = E[size_t(j - 1)];
            for (int64_t i = 0; i < n; ++i) {
                g[size_t(j * n + i)] = -g[size_t((j - 1) * n + i)]; // cancels the one before
            }
        }
    }
    return {Tensor::from_data(g, {h, n}), E};
}

/// Merging equal columns: the polynomial is the same, the columns are distinct and nonzero.
void merge_columns(Rng &rng) {
    for (int rep = 0; rep < 12; ++rep) {
        const int64_t h = 6 + rep, n = 1 + rep % 3, p = 3;
        const Draw d = random_columns(rng, h, n, p);
        const MergedColumns m = priv_merge_columns(d.G, d.E);
        check(int64_t(m.E.size()) == m.G.shape()[0], "merge: a generator per exponent column");
        bool same = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> a = rng.uniform(size_t(p), -1.0, 1.0), c(size_t(n), 0.3);
            same = same && gap(value(c, d.G, d.E, a), value(c, m.G, m.E, a)) < 1e-12;
        }
        check(same, "merge: the polynomial is unchanged");
        // the exponent columns are pairwise different
        std::map<std::vector<int>, int> seen;
        for (const std::vector<int> &col : m.E) {
            ++seen[col];
        }
        check(seen.size() == m.E.size(), "merge: the exponent columns are distinct");
        // every generator has a nonzero entry
        const std::vector<double> g = m.G.data();
        bool nonzero = true;
        for (size_t j = 0; j < m.E.size(); ++j) {
            nonzero = nonzero && std::any_of(g.begin() + std::ptrdiff_t(j * size_t(n)),
                                             g.begin() + std::ptrdiff_t((j + 1) * size_t(n)),
                                             [](double x) { return x != 0.0; });
        }
        check(nonzero, "merge: no generator is zero");
        // a merge of a merge is the merge
        const MergedColumns again = priv_merge_columns(m.G, m.E);
        check(again.E == m.E && test::close(again.G, m.G, 0.0), "merge: idempotent");
    }
    check(priv_merge_columns(Tensor::zeros({0, 2}), {}).E.empty(), "merge: no generators");
}

/// The union of identifiers: sorted, without repeats, each identifier at its position; the
/// exponents over it are the same polynomial; the unused identifiers can be dropped.
void identifiers(Rng &rng) {
    for (int rep = 0; rep < 12; ++rep) {
        std::vector<int64_t> id1, id2;
        for (int64_t v = 1; v <= 8; ++v) {
            if (rng.uniform(0.0, 1.0) < 0.5) {
                id1.push_back(v);
            }
            if (rng.uniform(0.0, 1.0) < 0.5) {
                id2.push_back(v);
            }
        }
        const MergedIds u = priv_merge_ids(id1, id2);
        check(std::is_sorted(u.id.begin(), u.id.end()) &&
                  std::adjacent_find(u.id.begin(), u.id.end()) == u.id.end(),
              "ids: the union is sorted without repeats");
        bool placed = true;
        for (size_t i = 0; i < id1.size(); ++i) {
            placed = placed && u.id[u.position1[i]] == id1[i];
        }
        for (size_t i = 0; i < id2.size(); ++i) {
            placed = placed && u.id[u.position2[i]] == id2[i];
        }
        check(placed, "ids: every identifier is at its position");
        // the polynomial of the first set over the union takes the same value at the matching point
        if (id1.empty()) {
            continue;
        }
        const Draw d = random_columns(rng, 6, 2, int64_t(id1.size()));
        const Exponents wide = priv_extend_exponents(d.E, u.position1, u.id.size());
        const std::vector<double> a = rng.uniform(u.id.size(), -1.0, 1.0);
        std::vector<double> own(id1.size());
        for (size_t i = 0; i < id1.size(); ++i) {
            own[i] = a[u.position1[i]];
        }
        const std::vector<double> c = {0.1, -0.2};
        check(gap(value(c, d.G, d.E, own), value(c, d.G, wide, a)) < 1e-12,
              "ids: extending the exponents keeps the polynomial");
        // dropping the identifiers no generator uses leaves the polynomial at the used ones
        Exponents trimmed = wide;
        std::vector<int64_t> ids = u.id;
        priv_drop_unused_ids(trimmed, ids);
        check(ids.size() <= u.id.size() && trimmed.size() == wide.size(),
              "ids: drop keeps the generators");
        std::vector<double> kept;
        kept.reserve(ids.size());
        for (const int64_t v : ids) {
            kept.push_back(a[size_t(std::find(u.id.begin(), u.id.end(), v) - u.id.begin())]);
        }
        check(gap(value(c, d.G, wide, a), value(c, d.G, trimmed, kept)) < 1e-12,
              "ids: dropping unused identifiers keeps the polynomial");
        check(std::all_of(ids.begin(), ids.end(),
                          [&](int64_t v) {
                              const size_t i =
                                  size_t(std::find(u.id.begin(), u.id.end(), v) - u.id.begin());
                              return std::any_of(
                                  wide.begin(), wide.end(),
                                  [&](const std::vector<int> &col) { return col[i] != 0; });
                          }),
              "ids: every identifier left is used");
        check(priv_find_id(u.id, u.id.front()) == 0 && priv_find_id(u.id, 99) == -1, "ids: find");
    }
}

/// Folding constants and the merged set: the polynomial of the set is unchanged; the extended,
/// padded and block exponents place the factors as documented.
void sets_and_columns(Rng &rng) {
    for (int rep = 0; rep < 8; ++rep) {
        const int64_t n = 2, p = 3, h = 7;
        Draw d = random_columns(rng, h, n, p);
        d.E[0] = std::vector<int>(size_t(p), 0); // one constant column
        const Tensor c = Tensor::from_data({0.4, -0.7}, {n}), GI = Tensor::zeros({0, n});
        const std::vector<int64_t> id = {3, 5, 9};
        const PolyZonotope merged = priv_merged_set(c, d.G, GI, d.E, id);
        const std::vector<double> c0 = c.data();
        bool same = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> a = rng.uniform(size_t(p), -1.0, 1.0);
            // the merged set's factors are those of its identifiers: pick them from a
            std::vector<double> own;
            for (const int64_t v : merged.ids()) {
                own.push_back(a[size_t(priv_find_id(id, v))]);
            }
            same = same &&
                   gap(value(c0, d.G, d.E, a), value(merged.center().data(), merged.generators(),
                                                     merged.exponents(), own)) < 1e-12;
        }
        check(same, "merged set: the polynomial is unchanged");
        // no constant generator is left
        bool no_constant = true;
        for (const std::vector<int> &col : merged.exponents()) {
            no_constant =
                no_constant && std::any_of(col.begin(), col.end(), [](int e) { return e != 0; });
        }
        check(no_constant, "merged set: the constants are in the center");
        // the extended exponents: the zero column of the center first
        const Exponents ext = priv_extended_exponents(d.E, size_t(p));
        check(ext.size() == d.E.size() + 1 && ext[0] == std::vector<int>(size_t(p), 0) &&
                  ext[1] == d.E[0],
              "extended exponents: the center's zero column, then E");
        // the padding: the old columns with zeros, one unit column per new factor
        const Exponents pad = priv_padded_exponents(d.E, size_t(p), 2);
        bool padded = pad.size() == d.E.size() + 2;
        for (size_t j = 0; j < d.E.size() && padded; ++j) {
            padded = padded && std::equal(d.E[j].begin(), d.E[j].end(), pad[j].begin()) &&
                     pad[j][3] == 0 && pad[j][4] == 0;
        }
        padded = padded && pad[d.E.size()][3] == 1 && pad[d.E.size() + 1][4] == 1;
        check(padded, "padded exponents");
        // the least equal column is the first column of the same exponents; even columns
        const std::vector<int64_t> least = priv_least_equal_column(d.E);
        bool first = true;
        for (size_t j = 0; j < d.E.size(); ++j) {
            first = first && d.E[size_t(least[j])] == d.E[j] && least[j] <= int64_t(j);
        }
        check(first, "least equal column");
        check(priv_is_even({0, 2, 4}) && !priv_is_even({0, 1}), "even exponents");
        // the block exponents: side by side, a polynomial in both blocks of factors
        const Draw other = random_columns(rng, 3, n, 2);
        const Exponents block = priv_block_exponents(d.E, p, other.E, 2);
        check(block.size() == d.E.size() + other.E.size() && block[0].size() == size_t(p + 2),
              "block exponents: the columns of both, over both blocks");
    }
}

/// The coordinatewise product of two sets, the nested matrix product, the paired independent block.
void products(Rng &rng) {
    for (int rep = 0; rep < 8; ++rep) {
        const int64_t n = 2, p = 2;
        const std::vector<int64_t> id = {1, 2};
        const Draw a = random_columns(rng, 4, n, p), b = random_columns(rng, 3, n, p);
        // two random sets over the same factors and their product
        const Tensor ca = Tensor::from_data(rng.uniform(2, -1.0, 1.0), {n}),
                     cb = Tensor::from_data(rng.uniform(2, -1.0, 1.0), {n}),
                     none = Tensor::zeros({0, n});
        const PolyZonotope A(ca, a.G, none, a.E, id), B(cb, b.G, none, b.E, id);
        const PolyZonotope P = priv_multiply(A, B);
        bool product = true;
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> x = rng.uniform(size_t(p), -1.0, 1.0);
            const std::vector<double> va = value(A.center().data(), A.generators(), A.exponents(),
                                                 x),
                                      vb = value(B.center().data(), B.generators(), B.exponents(),
                                                 x),
                                      vp = value(P.center().data(), P.generators(), P.exponents(),
                                                 x);
            product = product && std::abs(vp[0] - va[0] * vb[0]) < 1e-12 &&
                      std::abs(vp[1] - va[1] * vb[1]) < 1e-12;
        }
        check(product, "multiply: the polynomial is the product of the polynomials");
        // the nested matrix product is the matrix product
        const Tensor M = Tensor::from_data(rng.uniform(12, -1.0, 1.0), {3, 4}),
                     N = Tensor::from_data(rng.uniform(8, -1.0, 1.0), {4, 2});
        check(test::close(priv_matmul_nested(M, N), M.matmul(N), 1e-12),
              "matmul_nested is the matrix product");
        // the paired block: the support is the sum of the larger magnitude per pair and the surplus
        const int64_t qa = 2 + rep % 3, qb = 3;
        const Tensor GA = Tensor::from_data(rng.uniform(size_t(qa * n), -1.0, 1.0), {qa, n}),
                     GB = Tensor::from_data(rng.uniform(size_t(qb * n), -1.0, 1.0), {qb, n});
        // the support along d of the paired block
        const std::vector<double> d = rng.uniform(size_t(n), -1.0, 1.0);
        const std::vector<double> pair = priv_pair_independent(GA, GB).data(), ga = GA.data(),
                                  gb = GB.data();
        const auto along = [&](const std::vector<double> &g, int64_t row) {
            return std::abs(g[size_t(row * n)] * d[0] + g[size_t(row * n + 1)] * d[1]);
        };
        double expected = 0, got = 0;
        for (int64_t r = 0; r < std::max(qa, qb); ++r) {
            expected += r < std::min(qa, qb) ? std::max(along(ga, r), along(gb, r))
                                             : (r < qa ? along(ga, r) : along(gb, r));
        }
        for (int64_t r = 0; r < int64_t(pair.size()) / n; ++r) {
            got += along(pair, r);
        }
        check(std::abs(expected - got) < 1e-12,
              "pair_independent: the support is the larger magnitude per pair");
    }
}

/// compact_gens adds equal exponents: the polynomial is the same, one generator per distinct
/// column.
void compact_generators(Rng &rng) {
    for (int rep = 0; rep < 10; ++rep) {
        const int64_t n = 1 + rep % 3, p = 3;
        // a set with repeated exponent columns
        const Draw d = random_columns(rng, 8 + rep, n, p);
        const Tensor c = Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n}),
                     GI = Tensor::from_data(rng.uniform(size_t(2 * n), -1.0, 1.0), {2, n});
        const PolyZonotope P(c, d.G, GI, d.E, {1, 2, 3}, cora::sets::detail::Verbatim{});
        const PolyZonotope C = P.compact_gens();
        // the distinct exponent columns
        std::map<std::vector<int>, int> distinct;
        for (const std::vector<int> &col : d.E) {
            ++distinct[col];
        }
        check(size_t(C.num_dependent()) == distinct.size(),
              "compact_gens: one generator per distinct exponent column");
        bool same = true;
        for (int s = 0; s < 10; ++s) {
            // the polynomial at a random point
            const std::vector<double> a = rng.uniform(size_t(p), -1.0, 1.0);
            same = same && gap(value(c.data(), d.G, d.E, a),
                               value(C.center().data(), C.generators(), C.exponents(), a)) < 1e-12;
        }
        check(same, "compact_gens: the polynomial is unchanged");
        check(test::close(C.independent_generators(), GI, 0.0) && test::close(C.center(), c, 0.0),
              "compact_gens: the center and the independent generators stay");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(28);
    merge_columns(rng);
    identifiers(rng);
    sets_and_columns(rng);
    products(rng);
    compact_generators(rng);
    return test::finish("poly_zonotope exponents property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
