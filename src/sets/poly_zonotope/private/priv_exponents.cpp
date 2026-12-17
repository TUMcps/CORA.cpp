// priv_exponents - the exponent matrices and identifiers of polynomial zonotopes
//
// See also: priv.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/sets/contSet/polyZonotope/removeRedundantExponents.m
// CORA: global/functions/helper/sets/contSet/polyZonotope/mergeExpMatrix.m
// CORA: contSet/@polyZonotope/private/priv_multiply.m
// CORA.cpp: coracpp/polyZonotope/exponents

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Hashes ------------------------------------------------------------------------------------------

/// The first `count` numbers (a 2^26 + b) / 2^53 of a Mersenne twister seeded 5489, two words
/// each: a = word >> 5 and b = word >> 6.
std::vector<double> aux_draw(std::size_t count) {
    std::mt19937 gen(5489);
    std::vector<double> v(count);
    for (double &x : v) {
        const uint32_t a = gen() >> 5, b = gen() >> 6;
        x = (double(a) * 67108864.0 + double(b)) / 9007199254740992.0;
    }
    return v;
}

/// The FNV-1a hash of an exponent column.
std::size_t aux_hash_column(const std::vector<int> &col) {
    std::size_t hash = 1469598103934665603ULL;
    for (const int e : col) {
        hash = (hash ^ static_cast<std::size_t>(e)) * 1099511628211ULL;
    }
    return hash;
}

/// The size of the hash table for h columns: a power of two, at least 16 and 2 h.
std::size_t aux_table_size(std::size_t h) {
    std::size_t capacity = 16;
    while (capacity < 2 * h) {
        capacity *= 2;
    }
    return capacity;
}

/// The slot of column j in the open-addressing table of column indices: probed from the hash of
/// the column to the first slot that is free or holds a column equal to it.
std::size_t aux_probe(const std::vector<int64_t> &table, const Exponents &E, std::size_t j) {
    const std::size_t capacity = table.size();
    const std::size_t hash = aux_hash_column(E[j]);
    std::size_t slot = (hash ^ (hash >> 29)) & (capacity - 1);
    while (table[slot] >= 0 && E[std::size_t(table[slot])] != E[j]) {
        slot = (slot + 1) & (capacity - 1);
    }
    return slot;
}


// Picking ----------------------------------------------------------------------------------------

/// The entries of `all` at the positions `index`, in that order.
template <class T, class I>
std::vector<T> aux_pick(const std::vector<T> &all, const std::vector<I> &index) {
    std::vector<T> out;
    out.reserve(index.size());
    for (const I i : index) {
        out.push_back(all[std::size_t(i)]);
    }
    return out;
}


// Merging columns ---------------------------------------------------------------------------------

/// The values of G on the host, the columns that are not zero with the hash of their exponents,
/// and whether some column is zero.
struct Live {
    std::vector<double> g;
    std::vector<int64_t> live;
    std::vector<std::size_t> hash;
    bool changed = false;
};

Live aux_live_columns(const Tensor &G, const Exponents &E) {
    const int64_t h = G.shape()[0], n = G.shape()[1];
    Live out;
    out.g = G.data();
    out.hash.assign(std::size_t(h), 0);
    for (int64_t j = 0; j < h; ++j) {
        bool nonzero = false;
        for (int64_t i = 0; i < n && !nonzero; ++i) {
            nonzero = out.g[std::size_t(j * n + i)] != 0.0;
        }
        if (!nonzero) {
            out.changed = true;
            continue;
        }
        out.hash[std::size_t(j)] = aux_hash_column(E[std::size_t(j)]);
        out.live.push_back(j);
    }
    return out;
}

/// The first column of the group of equal exponents of each live column (-1 for the others), and
/// whether some group has more than one column.
struct Groups {
    std::vector<int64_t> first;
    bool repeated = false;
};

/// Groups the live columns of equal exponents: sorted by (hash, index), the runs of one hash
/// verified.
Groups aux_group_columns(const Live &L, const Exponents &E) {
    std::vector<int64_t> order = L.live;
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return L.hash[std::size_t(a)] != L.hash[std::size_t(b)]
                   ? L.hash[std::size_t(a)] < L.hash[std::size_t(b)]
                   : a < b;
    });
    Groups out;
    out.first.assign(L.hash.size(), -1);
    for (std::size_t r = 0; r < order.size();) {
        std::size_t end = r;
        while (end < order.size() &&
               L.hash[std::size_t(order[end])] == L.hash[std::size_t(order[r])]) {
            ++end;
        }
        std::vector<int64_t> leaders; // the distinct exponents of this run
        for (std::size_t t = r; t < end; ++t) {
            const int64_t j = order[t];
            int64_t lead = j;
            for (const int64_t l : leaders) {
                if (E[std::size_t(l)] == E[std::size_t(j)]) {
                    lead = l;
                    break;
                }
            }
            if (lead == j) {
                leaders.push_back(j);
            } else {
                out.repeated = true;
            }
            out.first[std::size_t(j)] = lead;
        }
        r = end;
    }
    return out;
}

/// The set without its zero columns: the live ones.
MergedColumns aux_without_zero(const Tensor &G, const Exponents &E,
                               const std::vector<int64_t> &live) {
    Exponents kept = aux_pick(E, live);
    return {priv_rows(G, live), std::move(kept)};
}

/// The groups of equal columns: the first column of each (its leader) and the columns of each in
/// order, the groups by their leaders.
struct Members {
    std::vector<int64_t> leaders;
    std::vector<std::vector<int64_t>> members;
};

Members aux_members(const Live &L, const std::vector<int64_t> &first) {
    Members out;
    std::vector<std::size_t> slot(L.hash.size(), 0);
    for (const int64_t j : L.live) {
        if (first[std::size_t(j)] == j) {
            slot[std::size_t(j)] = out.leaders.size();
            out.leaders.push_back(j);
            out.members.emplace_back();
        }
        out.members[slot[std::size_t(first[std::size_t(j)])]].push_back(j);
    }
    return out;
}

/// The order of the groups: columns of a single exponent vector first, then the sums, each by the
/// hash of its exponents (p factors), ties by the place of the first column (a stable sort).
std::vector<std::size_t> aux_group_order(const Members &M, const Exponents &E, std::size_t p) {
    const std::vector<double> hash_vec = priv_hash_vector(p);
    std::vector<double> key(M.leaders.size());
    for (std::size_t t = 0; t < M.leaders.size(); ++t) {
        double sum = 0.0;
        const std::vector<int> &col = E[std::size_t(M.leaders[t])];
        for (std::size_t i = 0; i < col.size(); ++i) {
            const double term = hash_vec[i] * double(col[i]);
            sum = i == 0 ? term : sum + term;
        }
        key[t] = sum;
    }
    std::vector<std::size_t> rank(M.leaders.size());
    std::iota(rank.begin(), rank.end(), std::size_t(0));
    std::sort(rank.begin(), rank.end(), [&](std::size_t a, std::size_t b) {
        const bool multiple_a = M.members[a].size() > 1, multiple_b = M.members[b].size() > 1;
        if (multiple_a != multiple_b) {
            return !multiple_a;
        }
        return key[a] != key[b] ? key[a] < key[b] : a < b;
    });
    return rank;
}

/// The generators (k x n, row-major) of the groups in the given order, and their exponents.
struct Summed {
    std::vector<double> merged;
    Exponents E;
};

/// A group adds up from its last column to the first, starting from zero.
Summed aux_sum_groups(const std::vector<double> &g, int64_t n, const Exponents &E, const Members &M,
                      const std::vector<std::size_t> &rank) {
    const auto k = int64_t(M.leaders.size());
    Summed out;
    out.merged.assign(std::size_t(n * k), 0.0);
    for (std::size_t t = 0; t < rank.size(); ++t) {
        const std::vector<int64_t> &group = M.members[rank[t]];
        out.E.push_back(E[std::size_t(M.leaders[rank[t]])]);
        for (int64_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (std::size_t m = group.size(); m-- > 0;) {
                sum = g[std::size_t(group[m] * n + i)] + sum;
            }
            out.merged[t * std::size_t(n) + std::size_t(i)] = sum;
        }
    }
    return out;
}

/// The rows of merged (k x n, row-major) that are not all zero.
std::vector<int64_t> aux_nonzero_rows(const std::vector<double> &merged, int64_t k, int64_t n) {
    std::vector<int64_t> nonzero;
    for (int64_t t = 0; t < k; ++t) {
        for (int64_t i = 0; i < n; ++i) {
            if (merged[std::size_t(t * n + i)] != 0.0) {
                nonzero.push_back(t);
                break;
            }
        }
    }
    return nonzero;
}

/// The groups of equal columns added up, in the order of the hash, and the sums that cancelled
/// (x and -x) removed.
MergedColumns aux_merge_groups(const Tensor &G, const Exponents &E, const Live &L,
                               const std::vector<int64_t> &first) {
    const int64_t n = G.shape()[1];
    const Members M = aux_members(L, first);
    const std::vector<std::size_t> rank = aux_group_order(M, E, E[std::size_t(L.live[0])].size());
    Summed sums = aux_sum_groups(L.g, n, E, M, rank);
    const auto k = int64_t(M.leaders.size());
    const std::vector<int64_t> nonzero = aux_nonzero_rows(sums.merged, k, n);
    const Tensor all = Tensor::like(G, sums.merged, {k, n});
    if (int64_t(nonzero.size()) == k) {
        return {all, std::move(sums.E)};
    }
    return {priv_rows(all, nonzero), aux_pick(sums.E, nonzero)};
}


// Identifiers -------------------------------------------------------------------------------------

/// The sorted union of two identifier lists, each identifier once.
std::vector<int64_t> aux_union(const std::vector<int64_t> &id1, const std::vector<int64_t> &id2) {
    std::vector<int64_t> all = id1;
    all.insert(all.end(), id2.begin(), id2.end());
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    return all;
}

/// Where each identifier of `id` sits in the sorted list `all`.
std::vector<std::size_t> aux_places(const std::vector<int64_t> &all,
                                    const std::vector<int64_t> &id) {
    std::vector<std::size_t> position;
    position.reserve(id.size());
    for (const int64_t v : id) {
        position.push_back(std::size_t(std::lower_bound(all.begin(), all.end(), v) - all.begin()));
    }
    return position;
}

/// The positions of the identifiers with a nonzero exponent in some column.
std::vector<std::size_t> aux_used_ids(const Exponents &E, std::size_t count) {
    std::vector<std::size_t> used;
    for (std::size_t i = 0; i < count; ++i) {
        if (std::any_of(E.begin(), E.end(),
                        [&](const std::vector<int> &col) { return col[i] != 0; })) {
            used.push_back(i);
        }
    }
    return used;
}

/// The columns of the set with all exponents 0 (the constants), and the other columns.
std::pair<std::vector<int64_t>, std::vector<int64_t>> aux_split_constants(const PolyZonotope &set) {
    std::vector<int64_t> constant, rest;
    for (int64_t j = 0; j < set.num_dependent(); ++j) {
        const std::vector<int> &col = set.exponents()[std::size_t(j)];
        (std::all_of(col.begin(), col.end(), [](int e) { return e == 0; }) ? constant : rest)
            .push_back(j);
    }
    return {constant, rest};
}

/// The exponent columns of all pairs of columns of Ea and Eb, the first the slower index, added.
Exponents aux_pair_exponents(const Exponents &Ea, const Exponents &Eb) {
    Exponents E;
    E.reserve(Ea.size() * Eb.size());
    for (const std::vector<int> &x : Ea) {
        for (const std::vector<int> &y : Eb) {
            std::vector<int> e = x;
            for (std::size_t i = 0; i < e.size(); ++i) {
                e[i] += y[i];
            }
            E.push_back(std::move(e));
        }
    }
    return E;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The hash vector ---------------------------------------------------------------------------

std::vector<double> priv_hash_vector(std::size_t p) {
    // 1. the first 256 numbers of the random stream of a Mersenne twister seeded 5489, once
    static const std::vector<double> table = aux_draw(256);
    // 2. a short vector is a prefix of them
    if (p <= table.size()) {
        return {table.begin(), table.begin() + std::ptrdiff_t(p)};
    }
    // 3. a longer one continues the same stream
    return aux_draw(p);
}


// The columns -----------------------------------------------------------------------------------

std::vector<int64_t> priv_least_equal_column(const Exponents &E) {
    // 1. the number of columns and a table of column indices (-1: free) of a power-of-two size
    const std::size_t h = E.size();
    std::vector<int64_t> table(aux_table_size(h), -1), rep(h);
    // 2. each column takes the slot of the first column equal to it, or a free one
    for (std::size_t j = 0; j < h; ++j) {
        const std::size_t slot = aux_probe(table, E, j);
        if (table[slot] < 0) {
            table[slot] = int64_t(j);
        }
        rep[j] = table[slot];
    }
    // 3. the first column of each kind
    return rep;
}

Tensor priv_rows(const Tensor &G, const std::vector<int64_t> &index) {
    // 1. the number of columns of G
    const int64_t n = G.shape()[1];
    // 2. no rows: an empty matrix
    if (index.empty()) {
        return G.zeros_like({0, n});
    }
    // 3. all rows in their order: the tensor itself
    if (int64_t(index.size()) == G.shape()[0]) {
        int64_t next = 0;
        if (std::all_of(index.begin(), index.end(), [&](int64_t j) { return j == next++; })) {
            return G;
        }
    }
    // 4. else the rows at the indices
    return G.take(index, -2);
}

bool priv_is_even(const std::vector<int> &exponents) {
    // 1. every exponent is even
    return std::all_of(exponents.begin(), exponents.end(), [](int e) { return e % 2 == 0; });
}

MergedColumns priv_merge_columns(const Tensor &G, const Exponents &E) {
    // 1. the number of generators
    const int64_t h = G.shape()[0];
    // 2. no generators: nothing to merge
    if (h == 0) {
        return {G, E};
    }
    // 3. the columns that are not zero, with a hash of their exponents
    const Live columns = aux_live_columns(G, E);
    // 4. the groups of columns with equal exponents
    const Groups groups = aux_group_columns(columns, E);
    // 5. no zero column and no two equal: the set as it is
    if (!groups.repeated && !columns.changed) {
        return {G, E};
    }
    // 6. no two columns equal: the columns as they are, the zero ones removed
    if (!groups.repeated) {
        return aux_without_zero(G, E, columns.live);
    }
    // 7. the groups add up (last column to first), ordered by the hash of their exponents
    return aux_merge_groups(G, E, columns, groups.first);
}


// The identifiers -------------------------------------------------------------------------------

MergedIds priv_merge_ids(const std::vector<int64_t> &id1, const std::vector<int64_t> &id2) {
    // 1. the merged identifiers
    MergedIds out;
    // 2. the sorted union of both lists
    out.id = aux_union(id1, id2);
    // 3. where each identifier of the first set sits in the union
    out.position1 = aux_places(out.id, id1);
    // 4. and of the second
    out.position2 = aux_places(out.id, id2);
    // 5. the union with the positions
    return out;
}

Exponents priv_extend_exponents(const Exponents &E, const std::vector<std::size_t> &position,
                                std::size_t rows) {
    // 1. zero exponents on all identifiers
    Exponents out(E.size(), std::vector<int>(rows, 0));
    // 2. the exponent of each identifier of the set at its position
    for (std::size_t j = 0; j < E.size(); ++j) {
        for (std::size_t i = 0; i < position.size(); ++i) {
            out[j][position[i]] = E[j][i];
        }
    }
    // 3. the exponents over all identifiers
    return out;
}


// The constants ---------------------------------------------------------------------------------

void priv_drop_unused_ids(Exponents &E, std::vector<int64_t> &id) {
    // 1. the identifiers with a nonzero exponent in some generator
    const std::vector<std::size_t> used = aux_used_ids(E, id.size());
    // 2. all are used: nothing to drop
    if (used.size() == id.size()) {
        return;
    }
    // 3. the used identifiers
    std::vector<int64_t> id_new = aux_pick(id, used);
    // 4. the rows of the unused identifiers leave every column
    for (std::vector<int> &col : E) {
        col = aux_pick(col, used);
    }
    // 5. the used identifiers
    id = std::move(id_new);
}

/// A generator of exponent 0 does not depend on a factor: it belongs to the center.
PolyZonotope priv_fold_constants(const PolyZonotope &set) {
    // 1. the constant generators and the others
    const auto [constant, rest] = aux_split_constants(set);
    // 2. no constant: the set as it is
    if (constant.empty()) {
        return set;
    }
    // 3. the others keep their exponents
    Exponents E = aux_pick(set.exponents(), rest);
    // 4. the constants add up in the center
    const Tensor c = set.center() + priv_rows(set.generators(), constant).sum(-2);
    // 5. the set of the others
    return {c,
            priv_rows(set.generators(), rest),
            set.independent_generators(),
            std::move(E),
            set.ids(),
            detail::Normalized{}};
}

PolyZonotope priv_merged_set(const Tensor &c, const Tensor &G, const Tensor &GI, const Exponents &E,
                             const std::vector<int64_t> &id) {
    // 1. equal columns merge first
    MergedColumns merged = priv_merge_columns(G, E);
    // 2. the set of the merged columns
    const PolyZonotope set(c, std::move(merged.G), GI, std::move(merged.E), id,
                           detail::Normalized{});
    // 3. the center takes the constants
    const PolyZonotope folded = priv_fold_constants(set);
    // 4. the exponents and identifiers of the folded set
    Exponents E_out = folded.exponents();
    std::vector<int64_t> id_out = folded.ids();
    // 5. the unused identifiers leave
    priv_drop_unused_ids(E_out, id_out);
    // 6. the set
    return {folded.center(),  folded.generators(), folded.independent_generators(),
            std::move(E_out), std::move(id_out),   detail::Normalized{}};
}

std::vector<int64_t> priv_append_fresh_ids(const std::vector<int64_t> &ids, int64_t count) {
    // 1. the identifiers so far
    std::vector<int64_t> out = ids;
    // 2. the new identifiers come from the process-wide counter, so no other set has them
    const std::vector<int64_t> fresh = PolyZonotope::fresh_ids(count);
    // 3. the identifiers with the new ones
    out.insert(out.end(), fresh.begin(), fresh.end());
    return out;
}

Exponents priv_extended_exponents(const Exponents &E, std::size_t rows) {
    // 1. the columns, with room for the zero column of the center and those of E
    Exponents out;
    out.reserve(E.size() + 1);
    // 2. the zero column of the center first
    out.emplace_back(rows, 0);
    // 3. then the columns of E
    out.insert(out.end(), E.begin(), E.end());
    // 4. the extended exponents
    return out;
}

Exponents priv_padded_exponents(const Exponents &E, std::size_t p, int64_t k) {
    // 1. the columns
    Exponents out;
    // 2. the old columns padded with zeros on the new factors
    for (const std::vector<int> &col : E) {
        std::vector<int> e = col;
        e.resize(p + std::size_t(k), 0);
        out.push_back(std::move(e));
    }
    // 3. one unit column per new factor
    for (int64_t j = 0; j < k; ++j) {
        std::vector<int> e(p + std::size_t(k), 0);
        e[p + std::size_t(j)] = 1;
        out.push_back(std::move(e));
    }
    // 4. the padded exponents
    return out;
}

PolyZonotope priv_absorb_rounding(const PolyZonotope &set) {
    // 1. the dimension n, the number q of independent generators, and the new factors k = q + n
    const int64_t n = set.dim(), q = set.independent_generators().shape()[0], k = q + n;
    // 2. the exponents of the old columns and one unit column per new factor
    Exponents E = priv_padded_exponents(set.exponents(), set.ids().size(), k);
    // 3. the generators, the independent ones, then the zero columns of the error box
    const Tensor G = Tensor::concat(
        {set.generators(), set.independent_generators(), set.center().zeros_like({n, n})}, -2);
    // 4. the set with the new factors and no independent generators
    return {set.center(),
            G,
            set.center().zeros_like({0, n}),
            std::move(E),
            priv_append_fresh_ids(set.ids(), k),
            detail::Verbatim{}};
}


Tensor priv_pair_independent(const Tensor &A, const Tensor &B) {
    // 1. the numbers of rows of A and B and of the paired rows
    const int64_t qa = A.shape()[0], qb = B.shape()[0], common = std::min(qa, qb);
    // 2. the half-sums of the paired rows, and their half-differences
    std::vector<Tensor> sums{(A.slice(-2, 0, common) + B.slice(-2, 0, common)) * 0.5};
    std::vector<Tensor> diffs{(A.slice(-2, 0, common) - B.slice(-2, 0, common)) * 0.5};
    // 3. the surplus of A goes behind the sums
    if (qa > common) {
        sums.push_back(A.slice(-2, common, qa));
    }
    // 4. the surplus of B goes behind the differences
    if (qb > common) {
        diffs.push_back(B.slice(-2, common, qb));
    }
    // 5. the sums, then the differences
    sums.insert(sums.end(), diffs.begin(), diffs.end());
    return Tensor::concat(sums, -2);
}

Tensor priv_matmul_nested(const Tensor &A, const Tensor &B) {
    // 1. the number of terms of each entry
    const int64_t k = A.shape().back();
    // 2. without terms: the product itself (zeros)
    if (k == 0) {
        return A.matmul(B);
    }
    // 3. the sum, undefined before the last term
    Tensor sum;
    // 4. the last term plus zero, then each earlier term plus the sum of those after it
    for (int64_t l = k; l-- > 0;) {
        const Tensor term = A.slice(-1, l, l + 1).multiply(B.slice(-2, l, l + 1));
        sum = l == k - 1 ? term + term.zeros_like() : term + sum;
    }
    // 5. the product
    return sum;
}

PolyZonotope priv_multiply(const PolyZonotope &a, const PolyZonotope &b) {
    // 1. the columns [c, G] of both sets
    const Tensor ga = Tensor::concat({a.center().expand_dims(0), a.generators()}, -2);
    const Tensor gb = Tensor::concat({b.center().expand_dims(0), b.generators()}, -2);
    // 2. the numbers of columns and the dimension
    const int64_t na = ga.shape()[0], nb = gb.shape()[0], n = a.dim();
    // 3. every pair, the first column the slower index
    const Tensor G = ga.reshape({na, 1, n}).multiply(gb.reshape({1, nb, n})).reshape({na * nb, n});
    // 4. the exponent columns of both sets, with the zero column of the center
    const Exponents Ea = priv_extended_exponents(a.exponents(), a.ids().size());
    const Exponents Eb = priv_extended_exponents(b.exponents(), b.ids().size());
    // 5. the sums of the exponent columns of every pair, in the order of the generators
    Exponents E = aux_pair_exponents(Ea, Eb);
    // 6. the set with center 0 and no independent generators
    return {a.center().zeros_like(), G, a.center().zeros_like({0, n}), std::move(E), a.ids(),
            detail::Verbatim{}};
}

int64_t priv_find_id(const std::vector<int64_t> &ids, int64_t id) {
    // 1. the first position of the identifier
    const auto it = std::find(ids.begin(), ids.end(), id);
    // 2. its index, or -1
    return it == ids.end() ? -1 : int64_t(it - ids.begin());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
