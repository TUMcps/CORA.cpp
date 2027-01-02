// reduce_valero - fewer generators for a zonotope, by the method of Valero et al.
//
// The generators are sorted by length. Two Gram-Schmidt-like runs start from the longest and the
// second longest generator; each adds, n - 1 times, the remaining generator that is longest after
// projection onto the complement of those chosen so far. Of the two sets of n generators P, the one
// of larger |det| is kept, its columns widened by 1 + sum |P^-1 g| over the m - order n shortest
// remaining generators g, which are removed. The result contains the zonotope and has at most
// order * n generators. If both runs give dependent generators, Girard's method is used. Not a
// batch.
//
// Syntax:
//           Zred = Z.reduce_valero();
//           Zred = Z.reduce_valero(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z; Z itself if it has at most order * n generators
//
// Guarantee: outer
//
// See also: reduce, reduce_scott
//
// References:
//    [1] C. E. Valero, M. Ceberio, D. Gonzalez-Arribas. "On minimal volume zonotope order
//        reduction", Automatica 2021.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Carlos Valero
// CORA: contSet/@zonotope/private/priv_reduceValero.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// A run of the selection: the n chosen generators (indices) and the others in their order.
struct Run {
    std::vector<int64_t> chosen, rest;
    bool dependent = false;
};

/// The index order of the values, largest first, a tie to the first.
std::vector<std::size_t> aux_descending(const std::vector<double> &values) {
    std::vector<std::size_t> order(values.size());
    for (std::size_t j = 0; j < order.size(); ++j) {
        order[j] = j;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return values[a] > values[b] || (values[a] == values[b] && a < b);
    });
    return order;
}

/// The Euclidean norm of the vector.
double aux_norm(const std::vector<double> &v) {
    double sum = 0.0;
    for (const double x : v) {
        sum += x * x;
    }
    return std::sqrt(sum);
}

/// The run that starts with the generator `start` of the sorted list: Gram-Schmidt on the host
/// values G (m, n), the generators with the longest remainder first.
Run aux_run(const std::vector<std::vector<double>> &G, int64_t start, int64_t n) {
    // 1. the first generator is chosen, the others remain
    Run run;
    run.chosen = {start};
    for (int64_t j = 0; j < int64_t(G.size()); ++j) {
        if (j != start) {
            run.rest.push_back(j);
        }
    }
    std::vector<std::vector<double>> basis = {G[std::size_t(start)]};
    for (double &x : basis[0]) {
        x /= aux_norm(G[std::size_t(start)]);
    }
    // 2. each step: the remaining generator longest after the projection joins
    while (int64_t(run.chosen.size()) < n) {
        std::vector<std::vector<double>> remainder;
        std::vector<double> length;
        for (const int64_t j : run.rest) {
            std::vector<double> g = G[std::size_t(j)];
            for (const auto &b : basis) {
                double dot = 0.0;
                for (std::size_t k = 0; k < g.size(); ++k) {
                    dot += b[k] * G[std::size_t(j)][k];
                }
                for (std::size_t k = 0; k < g.size(); ++k) {
                    g[k] -= dot * b[k];
                }
            }
            length.push_back(aux_norm(g));
            remainder.push_back(g);
        }
        // the remaining generators by the length of their remainder, longest first
        const std::vector<std::size_t> order = aux_descending(length);
        std::vector<int64_t> sorted;
        sorted.reserve(order.size());
        for (const std::size_t j : order) {
            sorted.push_back(run.rest[j]);
        }
        run.rest = sorted;
        if (!(length[order[0]] > 0.0)) {
            run.dependent = true;
            return run;
        }
        run.chosen.push_back(run.rest[0]);
        std::vector<double> next = remainder[order[0]];
        for (double &x : next) {
            x /= length[order[0]];
        }
        basis.push_back(next);
        run.rest.erase(run.rest.begin());
    }
    return run;
}


/// The generators (m, n) on the host, one row per generator.
std::vector<std::vector<double>> aux_host(const Tensor &G) {
    const int64_t n = G.shape()[1];
    const std::vector<double> flat = G.detach().data();
    std::vector<std::vector<double>> host(static_cast<std::size_t>(G.shape()[0]),
                                          std::vector<double>(static_cast<std::size_t>(n)));
    for (std::size_t i = 0; i < flat.size(); ++i) {
        host[i / std::size_t(n)][i % std::size_t(n)] = flat[i];
    }
    return host;
}

/// The generators sorted by length, longest first.
Tensor aux_sorted(const Tensor &G) {
    const std::vector<std::size_t> by_length =
        aux_descending(G.detach().vector_norm(Tensor::Norm::two, -1).data());
    return G.take(std::vector<int64_t>(by_length.begin(), by_length.end()), -2);
}

/// The better run of the two that start with the longest and the second longest generator, the
/// one with the larger volume of its chosen generators (0 if both are dependent).
std::pair<Run, double> aux_best_run(const Tensor &G) {
    Run best;
    double best_volume = 0.0;
    const std::vector<std::vector<double>> host = aux_host(G);
    for (int64_t start = 0; start < 2; ++start) {
        const Run run = aux_run(host, start, G.shape()[1]);
        const double volume =
            run.dependent ? 0.0 : priv_abs_det(G.detach().take(run.chosen, -2)).item();
        if (volume > best_volume) {
            best = run;
            best_volume = volume;
        }
    }
    return {best, best_volume};
}

/// The generators of the result: the chosen ones widened by the shortest others absorbed in them,
/// then the remaining others.
Tensor aux_absorb(const Tensor &G, const Run &best, int order, std::vector<char> &copied) {
    // 1. the others, the shortest first
    const int64_t n = G.shape()[1], m = G.shape()[0];
    const Tensor Rest = G.take(best.rest, -2);
    const std::vector<int64_t> shortest_first =
        priv_smallest(Rest.detach().vector_norm(Tensor::Norm::two, -1).data(), m - n);
    // 2. how many are absorbed
    const std::ptrdiff_t absorbed = std::clamp<int64_t>(m - order * n, 0, m - n);
    const std::vector<int64_t> taken(shortest_first.begin(), shortest_first.begin() + absorbed);
    const std::vector<int64_t> kept(shortest_first.begin() + absorbed, shortest_first.end());
    // 3. their coordinates in the chosen generators widen those
    const Tensor P = G.take(best.chosen, -2);
    const Tensor share = absorbed == 0 ? P.zeros_like().sum(-2, true)
                                       : P.matrix_transpose()
                                             .solve(Rest.take(taken, -2).matrix_transpose())
                                             .abs()
                                             .sum(-1, true);
    // 4. copies: a chosen generator that absorbed nothing, and the others
    for (const double part : share.detach().data()) {
        copied.push_back(char(part == 0.0));
    }
    copied.resize(std::size_t(n) + kept.size(), 1);
    // 5. the chosen generators widened, then the others
    return priv_stack_rows(P.multiply(share.reshape({n, 1}) + 1.0), Rest.take(kept, -2));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_valero are wrong.
void aux_check_inputs(const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_valero(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
        priv_check_range({c_, G_});
    }

    // 1. few enough generators: nothing to reduce
    if (nr_generators() <= order * dim()) {
        return *this;
    }
    // 2. the generators sorted by length, longest first
    const Tensor G = aux_sorted(G_);
    // 3. the better of two runs of Gram-Schmidt
    const auto [best, volume] = aux_best_run(G);
    // 4. dependent generators in both runs: Girard's method
    if (!(volume > 0.0)) {
        return reduce(order);
    }
    // 5. the shortest others are absorbed in the chosen generators
    std::vector<char> copied;
    const Zonotope S{c_, aux_absorb(G, best, order, copied)};
    return priv_copied_ids(S, *this, copied);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
