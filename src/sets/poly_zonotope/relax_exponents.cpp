// relax_exponents - a polynomial zonotope with fewer distinct monomials, enclosing the original
//
// A generator of the monomial x^a is merged into a generator whose exponents differ from a in one
// factor only (the target has the lower exponent there, both at least eta): x^a is replaced by
// x^b plus an error in the independent generators, the range of x^a - x^b on [-1, 1]. Every
// generator picks, among the targets, the one of the least error; the merges run from the leaves
// of the resulting forest to its roots. With the method "all" the graph of all admissible merges
// is returned as a symmetric matrix of the errors instead (relax_exponents_graph).
//
// Syntax:
//           S = pZ.relax_exponents();
//           S = pZ.relax_exponents(eta);
//           A = pZ.relax_exponents_graph(eta);
//
// Inputs:
//           pZ - a polynomial zonotope
//           eta - the least exponent of a merged factor, a nonnegative integer; optional, default 1
//
// Outputs:
//           S - a polynomial zonotope that contains pZ
//           A - the weights (h, h) of the merges, 0 where none is possible
//
// Guarantee: outer
//
// See also: compact, reduce
//
// References:
//    [1] T. Ladner et al. "Exponent relaxation of polynomial zonotopes and its applications in
//        formal neural network verification", AAAI, 2024.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@polyZonotope/relaxExponents.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The graph

/// The merge of one generator into another: the target and the weight of the merge.
struct Merge {
    std::size_t target = 0;
    double weight = 0.0;
};

/// The least and largest value of x^a - x^b over [-1, 1] (a and b nonnegative integers): the ends,
/// zero, and the points where the derivative a x^(a-1) - b x^(b-1) vanishes.
std::pair<double, double> aux_range(int a, int b) {
    std::vector<double> points = {-1.0, 0.0, 1.0};
    const int hi = std::max(a, b), lo = std::min(a, b);
    if (lo >= 1 && a != b) {
        // x^(hi-lo) = lo / hi
        const double r = std::pow(double(lo) / double(hi), 1.0 / double(hi - lo));
        points.push_back(r);
        if ((hi - lo) % 2 == 0) {
            points.push_back(-r);
        }
    }
    double least = INFINITY, largest = -INFINITY;
    for (const double x : points) {
        const double v = std::pow(x, a) - std::pow(x, b);
        least = std::min(least, v);
        largest = std::max(largest, v);
    }
    return {least, largest};
}

/// The error of a merge: the radius of the independent generator and the shift of the center.
struct Relax {
    double radius = 0.0;
    double shift = 0.0;
};

/// The error of the polynomial x^a - x^b in one factor; `target` is the exponent vector of the
/// generator that keeps its monomial, and `probe` the exponent whose zero makes the error
/// asymmetric.
Relax aux_error(int a, int b, int probe, const std::vector<int> &target) {
    const auto [dl, du] = aux_range(a, b);
    const double dc = (dl + du) / 2.0;
    const bool even = std::all_of(target.begin(), target.end(), [](int e) { return e % 2 == 0; });
    if (even) {
        // all exponents even: the error is halved, the center shifts
        return {du - dc, dc};
    }
    if (std::abs(dc) < numerics::kSymmetricError && probe != 0) {
        return {(du - dl) / 2.0, 0.0};
    }
    return {du - dl, 0.0};
}

/// The factor in which the exponents of two generators differ, or -1 if they differ in none or
/// in more than one.
int64_t aux_one_difference(const std::vector<int> &a, const std::vector<int> &b) {
    int64_t found = -1;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (a[k] != b[k]) {
            if (found >= 0) {
                return -1;
            }
            found = int64_t(k);
        }
    }
    return found;
}

/// Whether the generator with exponents `from` may be merged into `to`, which differ in the factor
/// k.
bool aux_admissible(const std::vector<int> &from, const std::vector<int> &to, std::size_t k,
                    int eta) {
    const int diff = from[k] - to[k];
    // from high to low, both at least eta, both odd or both even, or one step down to zero
    const bool similar = diff >= 0 && from[k] >= eta && to[k] >= eta;
    return similar && (diff % 2 == 0 || (diff == 1 && to[k] == 0));
}

/// The admissible merges as the matrix of the greedy successors (the merge of every generator of
/// the least weight) or, with `all`, all of them, over generators (h x n).
std::vector<Merge> aux_graph(const Exponents &E, const std::vector<double> &G, int64_t n, int eta,
                             std::vector<double> *all) {
    const std::size_t h = E.size();
    std::vector<Merge> succ(h);
    std::vector<bool> has(h, false);
    for (std::size_t i = 0; i < h; ++i) {
        for (std::size_t j = 0; j < h; ++j) {
            const int64_t k = aux_one_difference(E[i], E[j]);
            if (k < 0 || !aux_admissible(E[j], E[i], std::size_t(k), eta)) {
                continue;
            }
            // in one dimension, generators of the same sign are not merged
            if (n == 1 && (G[i] > 0) - (G[i] < 0) == (G[j] > 0) - (G[j] < 0)) {
                continue;
            }
            const int a = E[i][std::size_t(k)], b = E[j][std::size_t(k)];
            const double w = aux_error(a, b, a, E[i]).radius;
            if (all != nullptr) {
                (*all)[i * h + j] = w;
                (*all)[j * h + i] = w;
            } else if (!has[j] || succ[j].weight > w) {
                succ[j] = {i, w};
                has[j] = true;
            }
        }
    }
    // a generator without merge points to itself
    for (std::size_t j = 0; j < h; ++j) {
        if (!has[j]) {
            succ[j] = {j, -1.0};
        }
    }
    return succ;
}

/// The generators in the order of their merging: the leaves of every tree first, the root left out.
std::vector<std::size_t> aux_merge_order(const std::vector<Merge> &succ) {
    const std::size_t h = succ.size();
    std::vector<std::size_t> order;
    for (std::size_t root = 0; root < h; ++root) {
        if (succ[root].target != root) {
            continue;
        }
        // breadth first over the predecessors of the root
        std::vector<std::size_t> visited;
        std::deque<std::size_t> queue = {root};
        while (!queue.empty()) {
            const std::size_t node = queue.front();
            queue.pop_front();
            visited.push_back(node);
            for (std::size_t k = 0; k < h; ++k) {
                if (k != node && succ[k].target == node) {
                    queue.push_back(k);
                }
            }
        }
        // reversed, the root (last) dropped
        order.insert(order.end(), visited.rbegin(), visited.rend() - 1);
    }
    return order;
}


// The result --------------------------------------------------------------------------------------

/// The set of the center, the generators that are not zero with their exponents, the independent
/// generators (rows of n values) and the identifiers.
PolyZonotope aux_assemble(const Tensor &like, const std::vector<double> &c,
                          const std::vector<double> &G, const std::vector<double> &GI,
                          const Exponents &E, const std::vector<int64_t> &id, int64_t n) {
    std::vector<double> kept;
    Exponents kept_e;
    for (std::size_t j = 0; j < E.size(); ++j) {
        const auto first = G.begin() + std::ptrdiff_t(j * std::size_t(n));
        if (std::any_of(first, first + std::ptrdiff_t(n), [](double g) { return g != 0.0; })) {
            kept.insert(kept.end(), first, first + std::ptrdiff_t(n));
            kept_e.push_back(E[j]);
        }
    }
    const int64_t q = int64_t(GI.size()) / std::max<int64_t>(n, 1);
    return {Tensor::like(like, c, {n}), Tensor::like(like, kept, {int64_t(kept_e.size()), n}),
            Tensor::like(like, GI, {q, n}), kept_e, id};
}


// Merging -----------------------------------------------------------------------------------------

/// Adds every generator in the order to its successor (the center shifts, the error joins GI).
void aux_merge_all(const std::vector<Merge> &succ, const std::vector<std::size_t> &order, int64_t n,
                   std::vector<double> &G, std::vector<double> &c, std::vector<double> &GI,
                   Exponents &E) {
    for (const std::size_t i : order) {
        const std::size_t j = succ[i].target;
        const int64_t k = aux_one_difference(E[i], E[j]);
        const int a = E[i][std::size_t(k)], b = E[j][std::size_t(k)];
        const Relax e = aux_error(a, b, b, E[j]);
        for (int64_t r = 0; r < n; ++r) {
            const double gi = G[i * std::size_t(n) + std::size_t(r)];
            c[std::size_t(r)] += e.shift * gi;
            G[j * std::size_t(n) + std::size_t(r)] += gi;
            GI.push_back(e.radius * gi);
            G[i * std::size_t(n) + std::size_t(r)] = 0.0;
        }
        std::fill(E[i].begin(), E[i].end(), 0);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::relax_exponents are wrong.
void aux_check_inputs(int64_t eta) {
    if (!(eta >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "eta must be a nonnegative integer, got " + std::to_string(eta));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS PolyZonotope PolyZonotope::relax_exponents(int64_t eta) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(eta);
    }

    // 1. the successor of every generator
    const int64_t n = dim();
    std::vector<double> G = G_.data(), c = c_.data(), GI = GI_.data();
    const std::vector<Merge> succ = aux_graph(E_, G, n, int(eta), nullptr);
    // 2. the order of the merges, leaves first
    const std::vector<std::size_t> order = aux_merge_order(succ);
    // 3. each generator is added to its successor, with the error as an independent generator
    Exponents E = E_;
    aux_merge_all(succ, order, n, G, c, GI, E);
    // 4. the generators that remain
    return aux_assemble(c_, c, G, GI, E, id_, n);
}

CORA_FROM_NUMBERS Tensor PolyZonotope::relax_exponents_graph(int64_t eta) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(eta);
    }

    // 1. the weights of all merges
    const auto h = int64_t(E_.size());
    std::vector<double> weights(std::size_t(h * h), 0.0);
    // 2. the graph, symmetric
    (void)aux_graph(E_, G_.data(), dim(), int(eta), &weights);
    return Tensor::like(c_, weights, {h, h});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
