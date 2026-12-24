// priv_poly_cora_ops - the enclosure, the constructor and the reduction of polynomial zonotopes
//
// The enclosure of two sets of the same factors (zero generators dropped, equal exponents added,
// in this order), whose independent part is the linear combination of the two
// (PolyZonotope::enclose takes the zonotope enclose), and the reduction with girard (the
// generators ranked by their length with the even ones halved, the shortest past (o - 1) n boxed
// into the independent part by the zonotope reduction to order 1; the zero independent generators
// stay, which the constructor of PolyZonotope drops).
//
// Syntax:
//           PolyZonotope E = priv_poly_enclose_shared(A, B);
//           PolyZonotope C = priv_poly_construct(Z);
//           PolyZonotope R = priv_poly_reduce_cora(Z, order);
//
// Inputs:
//           A - the first polynomial zonotope
//           B - the second one, over the same factors
//           Z - the polynomial zonotope to construct or to reduce
//           order - the order to reduce to
//
// Outputs:
//           E - the enclosure of A and B
//           C - Z without zero generators and with equal exponents added
//           R - Z reduced to the order
//
// See also: priv_poly_ops.cpp, priv_lin_reach_poly.cpp
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Sparse polynomial zonotopes: a novel set representation for
//        reachability analysis", IEEE TAC, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       13-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polyZonotope/enclose.m
// CORA: contSet/@polyZonotope/polyZonotope.m
// CORA: contSet/@polyZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The squared length of each of the h dependent (an even one halved) and q independent
/// generators, added over the coordinates from the first, and their order: the longest first.
std::vector<std::size_t> aux_ranked(const PolyZonotope &Z) {
    const int64_t n = Z.dim(), h = Z.num_dependent(), q = Z.independent_generators().shape()[0];
    const Vec g = Z.generators().data(), gi = Z.independent_generators().data();
    std::vector<std::pair<double, std::size_t>> rank(std::size_t(h + q));
    for (int64_t r = 0; r < h + q; ++r) {
        const bool even = r < h && priv_is_even(Z.exponents()[std::size_t(r)]);
        double len = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double x = r >= h ? gi[std::size_t((r - h) * n + i)]
                                    : g[std::size_t(r * n + i)] * (even ? 0.5 : 1.0);
            len = x * x + len;
        }
        rank[std::size_t(r)] = {len, std::size_t(r)};
    }
    // equal lengths stay in order
    std::sort(rank.begin(), rank.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::vector<std::size_t> order;
    order.reserve(rank.size());
    for (const auto &entry : rank) {
        order.push_back(entry.second);
    }
    return order;
}

/// The set of the dependent generators dep and the independent ones ind of Z, with its center or
/// the origin.
PolyZonotope aux_pick(const PolyZonotope &Z, const std::vector<int64_t> &dep,
                      const std::vector<int64_t> &ind, bool with_center) {
    const int64_t n = Z.dim();
    Exponents E;
    for (const int64_t l : dep) {
        E.push_back(Z.exponents()[std::size_t(l)]);
    }
    const auto rows = [&](const Tensor &M, const std::vector<int64_t> &idx) {
        return idx.empty() ? M.zeros_like({0, n}) : priv_rows(M, idx);
    };
    return {with_center ? Z.center() : Z.center().zeros_like(),
            rows(Z.generators(), dep),
            rows(Z.independent_generators(), ind),
            std::move(E),
            Z.ids(),
            sets::detail::Verbatim{}};
}


/// The exponents of the enclosure: the new factor 0 on the first block, 1 on the second and on
/// the center column.
Exponents aux_enclose_exponents(const PolyZonotope &A) {
    Exponents E;
    for (int block = 0; block < 2; ++block) {
        for (const std::vector<int> &col : A.exponents()) {
            std::vector<int> c = col;
            c.push_back(block);
            E.push_back(std::move(c));
        }
    }
    std::vector<int> last(A.ids().size() + 1, 0);
    last.back() = 1;
    E.push_back(std::move(last));
    return E;
}

/// The factors of A and the new one.
std::vector<int64_t> aux_enclose_ids(const PolyZonotope &A) {
    std::vector<int64_t> id = A.ids();
    id.push_back((id.empty() ? 0 : *std::max_element(id.begin(), id.end())) + 1);
    return id;
}

/// The independent generators of the enclosure: the independent parts as zonotopes of the center
/// 0, combined.
Tensor aux_enclose_independent(const PolyZonotope &A, const PolyZonotope &B) {
    const Tensor zero = A.center().zeros_like();
    const Zonotope Z = priv_lin_comb(Zonotope(zero, A.independent_generators()),
                                     Zonotope(zero, B.independent_generators()));
    Tensor GI = Z.generators();
    const int64_t q = A.independent_generators().shape()[0];
    // as many generators in both: [(G1 + G2)/2; (c1 - c2)/2; (G1 - G2)/2], the center in the middle
    if (q == B.independent_generators().shape()[0]) {
        GI = Tensor::concat(
            {GI.slice(-2, 0, q), GI.slice(-2, 2 * q, 2 * q + 1), GI.slice(-2, q, 2 * q)}, -2);
    }
    return GI;
}

/// The indices of the dependent and independent generators that go and that stay.
struct Split {
    std::vector<int64_t> removed_dep, removed_ind, kept_dep, kept_ind;
};

/// The removed generators past (order - 1) n of the ranking, the kept ones in their order.
Split aux_split(const PolyZonotope &Z, int order) {
    const int64_t n = Z.dim(), h = Z.num_dependent(), q = Z.independent_generators().shape()[0];
    const std::vector<std::size_t> ranked = aux_ranked(Z);
    Split out;
    std::vector<char> gone(std::size_t(h + q), 0);
    for (std::size_t t = std::size_t((order - 1) * n); t < ranked.size(); ++t) {
        const int64_t r = int64_t(ranked[t]);
        gone[std::size_t(r)] = 1;
        (r < h ? out.removed_dep : out.removed_ind).push_back(r < h ? r : r - h);
    }
    for (int64_t l = 0; l < h; ++l) {
        if (!gone[std::size_t(l)]) {
            out.kept_dep.push_back(l);
        }
    }
    for (int64_t j = 0; j < q; ++j) {
        if (!gone[std::size_t(h + j)]) {
            out.kept_ind.push_back(j);
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The constructor and the enclosure ---------------------------------------------------------------

PolyZonotope priv_poly_construct(const PolyZonotope &Z) {
    // 1. zero generators dropped, equal exponents added
    MergedColumns m = priv_merge_columns(Z.generators(), Z.exponents());
    // 2. the constructed set
    return {Z.center(),     std::move(m.G), Z.independent_generators(),
            std::move(m.E), Z.ids(),        sets::detail::Verbatim{}};
}

PolyZonotope priv_poly_enclose_columns(const PolyZonotope &A, const PolyZonotope &B) {
    // 1. the midpoints and half-differences of the generators and of the centers
    const Tensor G = Tensor::concat({(A.generators() + B.generators()) * 0.5,
                                     (A.generators() - B.generators()) * 0.5,
                                     ((A.center() - B.center()) * 0.5).expand_dims(0)},
                                    -2);
    // 2. the exponents: the new factor 0 on the first block, 1 on the second and on the center
    Exponents E = aux_enclose_exponents(A);
    // 3. the factors, and the new one
    std::vector<int64_t> id = aux_enclose_ids(A);
    // 4. the independent parts, combined
    const Tensor GI = aux_enclose_independent(A, B);
    // 5. the enclosure, its columns as they are
    return {(A.center() + B.center()) * 0.5, G, GI, std::move(E), std::move(id),
            sets::detail::Verbatim{}};
}

PolyZonotope priv_poly_enclose_shared(const PolyZonotope &A, const PolyZonotope &B) {
    // 1. the enclosure, constructed
    return priv_poly_construct(priv_poly_enclose_columns(A, B));
}


// The reduction ----------------------------------------------------------------------------------

PolyZonotope priv_poly_reduce_cora(const PolyZonotope &Z, int order) {
    // 1. the number of states, of dependent and of independent generators
    const int64_t n = Z.dim(), h = Z.num_dependent(), q = Z.independent_generators().shape()[0];
    // 2. the set stays if it is small enough
    PolyZonotope out = Z;
    // 3. else the shortest generators are boxed
    if (int64_t(order) * n < h + q) {
        // a. the generators that go and those that stay
        const Split sp = aux_split(Z, order);
        // b. the removed ones boxed by the zonotope reduction to order 1
        const Zonotope boxed =
            priv_poly_construct(aux_pick(Z, sp.removed_dep, sp.removed_ind, false))
                .zonotope()
                .reduce(1);
        // c. joined to the kept ones
        out = priv_poly_plus(aux_pick(Z, sp.kept_dep, sp.kept_ind, true), boxed);
    }
    // 4. the factors no generator reads go
    Exponents E = out.exponents();
    std::vector<int64_t> id = out.ids();
    priv_drop_unused_ids(E, id);
    // 5. the reduced set
    return {out.center(), out.generators(), out.independent_generators(),
            std::move(E), std::move(id),    sets::detail::Verbatim{}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
