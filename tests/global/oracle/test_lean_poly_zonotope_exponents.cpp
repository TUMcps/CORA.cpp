// test_lean_poly_zonotope_exponents - the exponent matrices and identifiers against the oracle
//
// The helpers of priv_exponents.cpp (the hash of the exponent columns, the merge of equal columns,
// the union and placement of identifiers, the constants folded into the center, the unused
// identifiers dropped, the padded and extended exponents, the products of columns) against the
// oracle's polyZonotope ops, bit for bit at nearest, on sets built to reach each branch (p = 255,
// 256 and 300 take minutes in the oracle: only with CORACPP_ORACLE_SLOW): over 256
// factors, groups of six equal columns, cancelling sums, zero columns at the ends, identifiers out
// of order, disjoint, nested and identical, independent parts of different counts, constant
// columns. priv_multiply is compared directly with PolyZonotope.mul, priv_least_equal_column by
// compactGens. A group that sums to zero is compared after compact: CORA's constructor keeps its
// zero column, CORA.cpp's drops it (docs/cora-differences.md). priv_find_id and priv_is_even are
// compared through the oracle tests of replaceId, rmId, onlyId, getSubset and reduce.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       16-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: coracpp/polyZonotope/exponents
// ORACLE: coracpp/polyZonotope/compact_gens
// ORACLE: contSet/@polyZonotope/private/priv_multiply.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "sets/poly_zonotope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The factor counts of the compact case: p = 300 (minutes in the oracle) only when slow is on.
std::vector<std::size_t> ps_compact() {
    if (std::getenv("CORACPP_ORACLE_SLOW") != nullptr) {
        return {4, 300};
    }
    return {4};
}

/// The columns of a set: n dimensions, the exponent columns E over the identifiers id, q
/// independent generators, random numbers.
struct Raw {
    Tensor c, G, GI;
    Exponents E;
    std::vector<int64_t> id;
};

Raw aux_raw(oracle::Random &rnd, int64_t n, const Exponents &E, std::vector<int64_t> id,
            int64_t q = 0) {
    const int64_t h = int64_t(E.size());
    return {rnd.vector(n), rnd.matrix(n, h), rnd.matrix(n, q), E, std::move(id)};
}

PolyZonotope aux_set(const Raw &r) {
    return {r.c.squeeze(-1), r.G.matrix_transpose(), r.GI.matrix_transpose(), r.E, r.id};
}

lean::PolyZonotope aux_lean(const Raw &r) {
    return lean::PolyZonotope::construct(r.c, r.G, r.GI, r.E, r.id);
}

/// The unit column of factor i among p factors, times e.
std::vector<int> aux_unit(std::size_t p, std::size_t i, int e = 1) {
    std::vector<int> col(p, 0);
    col[i] = e;
    return col;
}

/// h columns over p factors with exponents in 0..3, no zero column.
Exponents aux_columns(oracle::Random &rnd, std::size_t h, std::size_t p) {
    Exponents E;
    for (std::size_t l = 0; l < h; ++l) {
        std::vector<int> col(p, 0);
        for (int &e : col) {
            e = static_cast<int>(rnd.uniform(0, 4));
        }
        col[l % p] = 1 + col[l % p] % 3;
        E.push_back(col);
    }
    return E;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // two exponent columns with one hash are still two columns
    const MergedColumns two = priv_merge_columns(
        Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{636, 1798263957, 0}, {186, 1798267537, 76980662}});
    test::check(two.G.shape()[0] == 2 && two.E.size() == 2,
                "a collision of the hash merges nothing");

    // the merge of equal columns in the order of the hash, on every branch
    oracle::run("polyZonotope.constructor", [](oracle::Random &rnd) {
        // p = 257: the columns are hashed with a vector longer than the stored 256
        std::vector<std::size_t> ps = {1, 2, 257};
        if (std::getenv("CORACPP_ORACLE_SLOW") != nullptr) {
            ps.insert(ps.end(), {255, 256, 300});
        }
        for (const std::size_t p : ps) {
            Exponents E = aux_columns(rnd, 7, p);
            E[4] = E[1];
            E[6] = E[1];
            E[5] = E[0];
            const Raw r = aux_raw(rnd, 2, E, oracle::poly_ids(int64_t(p)), 1);
            oracle::check("p = " + std::to_string(p), aux_set(r), aux_lean(r));
        }
        // a group of six equal columns among others, ahead of and after them
        {
            Exponents E = aux_columns(rnd, 12, 4);
            for (const std::size_t l : {2, 3, 5, 7, 8, 11}) {
                E[l] = E[2];
            }
            const Raw r = aux_raw(rnd, 3, E, oracle::poly_ids(4));
            oracle::check("group of six", aux_set(r), aux_lean(r));
        }
        // sums that cancel: x and -x (a group that disappears), and x, -x, y
        {
            Exponents E = aux_columns(rnd, 6, 3);
            E[1] = E[0];
            E[2] = E[0];
            Raw r = aux_raw(rnd, 2, E, oracle::poly_ids(3));
            const std::vector<double> g = r.G.data();
            std::vector<double> data = g;
            for (int64_t i = 0; i < 2; ++i) {
                data[std::size_t(i * 6 + 1)] = -g[std::size_t(i * 6)];
            }
            r.G = Tensor::from_data(data, {2, 6});
            oracle::check("a pair cancels", aux_set(r), aux_lean(r));
            for (int64_t i = 0; i < 2; ++i) {
                data[std::size_t(i * 6 + 2)] = 0.0;
            }
            r.G = Tensor::from_data(data, {2, 6});
            // a zero sum: the constructor of CORA keeps it, CORA.cpp's not, so after compact
            oracle::check("a group cancels", aux_set(r).compact(), aux_lean(r).compact());
        }
        // zero generators first and last, and a single generator
        {
            Exponents E = aux_columns(rnd, 5, 3);
            Raw r = aux_raw(rnd, 2, E, oracle::poly_ids(3));
            std::vector<double> data = r.G.data();
            for (int64_t i = 0; i < 2; ++i) {
                data[std::size_t(i * 5)] = 0.0;
                data[std::size_t(i * 5 + 4)] = 0.0;
            }
            r.G = Tensor::from_data(data, {2, 5});
            oracle::check("zero columns at the ends", aux_set(r), aux_lean(r));
            const Raw one = aux_raw(rnd, 2, {aux_unit(3, 1, 2)}, oracle::poly_ids(3));
            oracle::check("one column", aux_set(one), aux_lean(one));
        }
    });

    // rows by their indices: all in order, a part, another order without and with a fixed row
    const Tensor three({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}});
    for (const auto &[index, rows] :
         std::vector<std::pair<std::vector<int64_t>, std::vector<double>>>{
             {{0, 1, 2}, {1, 2, 3, 4, 5, 6}},
             {{2, 0, 1}, {5, 6, 1, 2, 3, 4}},
             {{2, 1, 0}, {5, 6, 3, 4, 1, 2}},
             {{1, 0, 2}, {3, 4, 1, 2, 5, 6}},
             {{0, 1}, {1, 2, 3, 4}},
             {{1, 1, 2}, {3, 4, 3, 4, 5, 6}},
             {{2}, {5, 6}},
             {{}, {}}}) {
        const Tensor got = priv_rows(three, index);
        test::check(got.shape() == std::vector<int64_t>{int64_t(index.size()), 2} &&
                        got.data() == rows,
                    "priv_rows: " + std::to_string(index.size()) + " rows");
    }

    // every dependent generator boxed, the longest first: each goes with its own exponents, of
    // which the even ones are halved
    oracle::run("polyZonotope.reduce", [](oracle::Random &rnd) {
        for (const std::vector<double> &length : std::vector<std::vector<double>>{
                 {1, 8}, {8, 1}, {1, 64, 8}, {8, 1, 64}, {64, 8, 1}, {1, 8, 64, 512}}) {
            const std::size_t h = length.size();
            // the exponents 2, 1, 4, 3: even and odd in turn
            Exponents E;
            for (std::size_t l = 0; l < h; ++l) {
                E.push_back(aux_unit(h, l, l % 2 == 0 ? 2 + int(l) : int(l)));
            }
            for (const int64_t q : {0, 2}) {
                for (const int order : {1, 2}) {
                    Raw r = aux_raw(rnd, 1, E, oracle::poly_ids(int64_t(h)), q);
                    r.G = Tensor::from_data(length, {1, int64_t(h)}) + r.G * 0x1p-4;
                    oracle::check("boxed by length, h = " + std::to_string(h) + ", order " +
                                      std::to_string(order),
                                  aux_set(r).reduce(order), aux_lean(r).reduce(order));
                }
            }
        }
    });

    // compact: the constants into the center, the unused identifiers dropped
    oracle::run("polyZonotope.compact", [](oracle::Random &rnd) {
        // only constant columns: every identifier goes
        {
            Exponents E(5, std::vector<int>(3, 0));
            const Raw r = aux_raw(rnd, 2, E, oracle::poly_ids(3), 2);
            oracle::check("only constants", aux_set(r).compact(), aux_lean(r).compact());
        }
        // several constants, equal columns, and factors that nothing reads
        for (const std::size_t p : ps_compact()) {
            Exponents E = aux_columns(rnd, 8, p);
            E[2] = std::vector<int>(p, 0);
            E[5] = std::vector<int>(p, 0);
            E[7] = E[3];
            const Raw r = aux_raw(rnd, 3, E, oracle::poly_ids(int64_t(p)), 1);
            oracle::check("p = " + std::to_string(p), aux_set(r).compact(), aux_lean(r).compact());
        }
        // every factor read: nothing dropped
        {
            Exponents E = {aux_unit(3, 0), aux_unit(3, 1), aux_unit(3, 2, 2)};
            const Raw r = aux_raw(rnd, 2, E, oracle::poly_ids(3));
            oracle::check("all used", aux_set(r).compact(), aux_lean(r).compact());
        }
    });

    // the union of the identifiers and their placement: out of order, disjoint, nested, identical
    oracle::run("polyZonotope.exactPlus", [](oracle::Random &rnd) {
        const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> cases = {
            {{3, 5, 7}, {3, 5, 7}}, {{9, 3, 7, 5}, {5, 11, 3}},  {{3, 5}, {7, 9, 11}},
            {{3, 5, 7, 9}, {5, 7}}, {{11, 9}, {3, 5, 7, 9, 11}}, {{4}, {3}},
        };
        for (const auto &[ia, ib] : cases) {
            const std::size_t pa = ia.size(), pb = ib.size();
            const Raw a = aux_raw(rnd, 2, aux_columns(rnd, 5, pa), ia, 1);
            const Raw b = aux_raw(rnd, 2, aux_columns(rnd, 4, pb), ib, 2);
            oracle::check("ids " + std::to_string(ia.size()) + " and " + std::to_string(ib.size()),
                          aux_set(a).exact_plus(aux_set(b)), aux_lean(a).exact_plus(aux_lean(b)));
        }
    });

    // the independent parts of different counts, on either side, and none
    oracle::run("polyZonotope.linComb", [](oracle::Random &rnd) {
        for (const auto &[qa, qb] : {std::pair{0, 0}, {3, 1}, {1, 3}, {2, 2}, {0, 2}, {2, 0}}) {
            const Raw a = aux_raw(rnd, 2, aux_columns(rnd, 4, 3), oracle::poly_ids(3), qa);
            const Raw b = aux_raw(rnd, 2, aux_columns(rnd, 3, 3), oracle::poly_ids(3), qb);
            const std::string what = std::to_string(qa) + " and " + std::to_string(qb);
            oracle::check_renamed("linComb " + what, aux_set(a).linear_combination(aux_set(b)),
                                  aux_lean(a).linear_combination(aux_lean(b)));
            oracle::check_renamed("convHull " + what, aux_set(a).convex_hull(aux_set(b)),
                                  aux_lean(a).convex_hull(aux_lean(b)));
        }
    });

    // the padded exponents and the fresh identifiers: factors added for the independent part
    oracle::run("polyZonotope.restructure", [](oracle::Random &rnd) {
        for (const int64_t q : {0, 1, 4}) {
            const Raw r = aux_raw(rnd, 2, aux_columns(rnd, 4, 3), oracle::poly_ids(3), q);
            oracle::check_renamed("q = " + std::to_string(q), aux_set(r).restructure(),
                                  aux_lean(r).restructure());
        }
    });

    // the extended exponents and the nested sums of the matrix product, and of the cubic map
    oracle::run("polyZonotope.matMap", [](oracle::Random &rnd) {
        for (const auto &[n, k, m] : {std::tuple{1, 1, 1}, {1, 5, 1}, {2, 4, 3}}) {
            const Raw a = aux_raw(rnd, n * k, aux_columns(rnd, 4, 3), {3, 5, 7}, 1);
            const Raw b = aux_raw(rnd, k * m, aux_columns(rnd, 3, 3), {7, 5, 9}, 0);
            oracle::check(aux_set(a).matrix_map(aux_set(b), n, k, m),
                          aux_lean(a).matrix_map(aux_lean(b), n, k, m));
        }
    });

    // the product of two sets over the same factors, the center among the columns: priv_multiply
    oracle::run("polyZonotope.mul", [](oracle::Random &rnd) {
        for (const auto &[ha, hb, p] : {std::tuple{1, 1, 1}, {3, 2, 2}, {5, 4, 3}, {2, 6, 4}}) {
            Exponents Ea = aux_columns(rnd, std::size_t(ha), std::size_t(p));
            Exponents Eb = aux_columns(rnd, std::size_t(hb), std::size_t(p));
            // a constant column in the one, a repeated column in the other
            Ea[0] = std::vector<int>(std::size_t(p), 0);
            if (hb > 2) {
                Eb[2] = Eb[0];
            }
            const std::vector<int64_t> id = oracle::poly_ids(p);
            const Raw a = aux_raw(rnd, 2, Ea, id), b = aux_raw(rnd, 2, Eb, id);
            const PolyZonotope A = aux_set(a), B = aux_set(b);
            oracle::check("priv_multiply " + std::to_string(ha) + ", " + std::to_string(hb),
                          priv_multiply(A, B), aux_lean(a).mul(aux_lean(b)));
        }
    });

    // equal columns added, nothing dropped (priv_least_equal_column), on unmerged sets
    oracle::run("polyZonotope.compactGens", [](oracle::Random &rnd) {
        for (const std::size_t h : {1, 2, 6, 11, 40}) {
            const std::size_t p = 3;
            Exponents E = aux_columns(rnd, h, p);
            for (std::size_t l = 3; l < h; l += 3) {
                E[l] = E[l / 3];
            }
            if (h > 5) {
                E[h - 1] = E[1];
            }
            const Raw r = aux_raw(rnd, 2, E, oracle::poly_ids(int64_t(p)), 1);
            const PolyZonotope P(r.c.squeeze(-1), r.G.matrix_transpose(), r.GI.matrix_transpose(),
                                 r.E, r.id, cora::sets::detail::Verbatim{});
            oracle::check("h = " + std::to_string(h), P.compact_gens(),
                          lean::PolyZonotope(P).compact_gens());
        }
    });

    return test::finish("lean poly_zonotope exponents");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
