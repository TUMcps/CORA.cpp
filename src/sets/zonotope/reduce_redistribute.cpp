// reduce_redistribute - fewer generators for a zonotope, the removed ones added to the others
//
// The nonzero generators of smallest length are removed; each is distributed over a frame of n
// kept generators: the one it is most aligned with and n - 1 that are least aligned with each
// other, and added to their lengths (|frame^-1 g| per unit length). The kept generators keep their
// directions and grow. The result contains the zonotope and has at most floor(order * n)
// generators. With at most n * order nonzero generators the zonotope is returned as it is. Not a
// batch.
//
// Syntax:
//           Zred = Z.reduce_redistribute();
//           Zred = Z.reduce_redistribute(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_combastel
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceRedistribute.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The index of the first largest entry of the values.
std::size_t aux_argmax(const std::vector<double> &values) {
    std::size_t best = 0;
    for (std::size_t j = 1; j < values.size(); ++j) {
        if (values[j] > values[best]) {
            best = j;
        }
    }
    return best;
}

/// The n kept generators (as indices into the rows of the normalized generators) that are least
/// aligned: the most aligned pair is split by removing one, until n are left.
std::vector<int64_t> aux_least_aligned(const Tensor &normalized, int64_t n) {
    // 1. the alignment |g_i . g_j| of every pair, none with itself
    const int64_t k = normalized.shape()[0];
    std::vector<double> align =
        normalized.detach().matmul(normalized.detach().matrix_transpose()).abs().data();
    for (int64_t i = 0; i < k; ++i) {
        align[std::size_t(i * k + i)] = 0.0;
    }
    // 2. while more than n are left, drop the row of the most aligned pair
    std::vector<int64_t> alive(static_cast<std::size_t>(k));
    for (int64_t i = 0; i < k; ++i) {
        alive[std::size_t(i)] = i;
    }
    while (int64_t(alive.size()) > n) {
        std::vector<double> column_max(alive.size());
        std::vector<std::size_t> column_row(alive.size());
        for (std::size_t c = 0; c < alive.size(); ++c) {
            std::vector<double> column;
            column.reserve(alive.size());
            for (const int64_t r : alive) {
                column.push_back(align[std::size_t(r * k + alive[c])]);
            }
            column_row[c] = aux_argmax(column);
            column_max[c] = column[column_row[c]];
        }
        alive.erase(alive.begin() + std::ptrdiff_t(column_row[aux_argmax(column_max)]));
    }
    return alive;
}

/// The kept generators Grem (k, n) enlarged by the removed generators Gdel (r, n).
Tensor aux_scaled_generators(const Tensor &Grem, const Tensor &Gdel) {
    // 1. the lengths and the unit directions of the kept generators
    const int64_t k = Grem.shape()[0], n = Grem.shape()[1];
    const Tensor length = Grem.vector_norm(Tensor::Norm::two, -1).expand_dims(-1);
    const Tensor normalized = Grem.detach().divide(length.detach());
    // 2. the n least aligned kept generators
    const std::vector<int64_t> perpendicular = aux_least_aligned(normalized, n);
    // 3. each removed generator: a frame of the most aligned and n - 1 others
    Tensor scale = length.ones_like();
    for (int64_t i = 0; i < Gdel.shape()[0]; ++i) {
        const Tensor gd = Gdel.slice(-2, i, i + 1);
        const std::vector<double> aligned =
            normalized.matmul(gd.detach().matrix_transpose()).abs().reshape({k}).data();
        const int64_t picked = int64_t(aux_argmax(aligned));
        std::vector<int64_t> chosen;
        for (const int64_t j : perpendicular) {
            if (j != picked) {
                chosen.push_back(j);
            }
        }
        if (int64_t(chosen.size()) == n) {
            // the picked one is not among them: drop the one most aligned with it
            std::vector<double> with_picked;
            with_picked.reserve(chosen.size());
            for (const int64_t j : chosen) {
                with_picked.push_back(
                    std::abs(normalized.slice(-2, picked, picked + 1)
                                 .matmul(normalized.slice(-2, j, j + 1).matrix_transpose())
                                 .item()));
            }
            chosen.erase(chosen.begin() + std::ptrdiff_t(aux_argmax(with_picked)));
        }
        chosen.push_back(picked);
        // 4. the share of the removed generator in the frame, relative to the lengths
        const Tensor frame = normalized.take(chosen, -2).matrix_transpose();
        const Tensor share = frame.solve(gd.matrix_transpose()).abs();
        std::vector<double> onehot(std::size_t(n) * std::size_t(k), 0.0);
        for (std::size_t c = 0; c < chosen.size(); ++c) {
            onehot[c * std::size_t(k) + std::size_t(chosen[c])] = 1.0;
        }
        const Tensor spread = Tensor::like(Grem, onehot, {n, k});
        scale = scale + spread.matrix_transpose().matmul(share.divide(length.take(chosen, -2)));
    }
    // kept generators that are parallel span no frame
    if (scale.detach().isnan().max().item() != 0.0) {
        CORA_FAIL(Error::not_supported, std::string("the kept generators are parallel; use "
                                                    "reduce('girard', order)"));
    }
    return Grem.multiply(scale);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_redistribute are wrong.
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

Zonotope Zonotope::reduce_redistribute(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
        priv_check_range({c_, G_});
    }

    // 1. the nonzero generators
    const Tensor G = priv_nonzero_generators(G_);
    const int64_t count = G.shape()[0], n = dim();
    // 2. few enough: nothing to reduce
    if (count <= n * order) {
        return *this;
    }
    // 3. the shortest are removed, floor(order * n) stay
    const std::vector<int64_t> removed =
        priv_smallest(G.detach().vector_norm(Tensor::Norm::two, -1).data(), count - n * order);
    // 4. the kept generators, enlarged by the removed ones
    const Tensor kept = G.take(priv_complement(count, removed), -2);
    const Zonotope S{c_, aux_scaled_generators(kept, G.take(removed, -2))};
    // 5. a generator that did not grow keeps its factor
    return id_ ? priv_copied_ids(S, *this, priv_same_rows(S.G_, kept)) : S;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
