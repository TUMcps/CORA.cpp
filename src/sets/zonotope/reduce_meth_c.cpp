// reduce_meth_c - fewer generators for a zonotope, by Method C of Kopetzki et al.
//
// The picked generators (smallest Girard metric) are normalized by the box of all generators,
// W = diag(sum |G|) over the rows, then filtered: the filter_length1 longest, of their n-subsets
// the filter_length2 of largest |det|, of these the one P (columns normalized) whose parallelotope
// P box(P^-1 Z) has the least volume. The picked generators are enclosed by W P box(P^+ W^+ g),
// the others stay. With at most n * order nonzero generators the zonotope is returned as it is.
// The result contains the zonotope. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_meth_c();
//           Zred = Z.reduce_meth_c(order);
//           Zred = Z.reduce_meth_c(order, filter_length1);
//           Zred = Z.reduce_meth_c(order, filter_length1, filter_length2);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//           filter_length1 - how many of the longest normalized generators are considered, at least
//             n; optional, default n + 8
//           filter_length2 - how many n-subsets of largest |det| are scored, at least 1; optional,
//             default n + 3
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_meth_a, reduce_meth_b
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethC.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The n unit directions, one per row, of the parallelotope of least volume: among the subsets of
/// n of the filter_length1 longest normalized generators (columns of Gn, shape (n, count)), the
/// filter_length2 of largest |det|; the volume is taken for the original generators Gz.
Tensor aux_directions(const Tensor &normalized, const Tensor &Gz, int64_t n,
                      std::optional<int> filter_length1, std::optional<int> filter_length2) {
    // 1. the filters: the longest generators, the subsets of largest |det|
    const Tensor Gn = normalized.detach().matrix_transpose();
    const int64_t count = Gn.shape()[1];
    const int length1 = std::min<int>(filter_length1.value_or(int(n) + 8), int(count));
    const int length2 = std::min<int>(filter_length2.value_or(int(n) + 3), int(count));
    const Tensor members = priv_subsets(priv_longest_generators(Gn, length1), n);
    const Tensor candidates = priv_column_subsets(Gn, members);
    const Tensor best = priv_largest_volumes(candidates, length2, count);
    // 2. of those the subset whose parallelotope has the least volume
    const Tensor chosen = priv_least_volume(members, candidates, best, Gz, 1);
    // 3. the directions, normalized, one per row
    const Tensor P0 = normalized.take(chosen.reshape({n}), -2);
    return P0.divide(P0.vector_norm(Tensor::Norm::two, -1).expand_dims(-1));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_meth_c are wrong.
void aux_check_inputs(const Tensor &G, int order, std::optional<int> length1,
                      std::optional<int> length2, int64_t n) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
    if ((length1 && !(*length1 >= n)) || (length2 && !(*length2 >= 1))) {
        CORA_FAIL(Error::wrong_value,
                  "the filter lengths must be at least " + std::to_string(n) + " and 1");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_meth_c(int order, std::optional<int> filter_length1,
                                 std::optional<int> filter_length2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order, filter_length1, filter_length2, dim());
    }

    // 1. the generators that stay and those that are reduced, for products that exist
    priv_check_products(G_);
    const auto [unreduced, picked] = priv_picked_generators(G_, order);
    // 2. nothing to reduce
    if (picked.shape()[0] == 0) {
        return *this;
    }
    // 3. W: the box of all generators; the picked generators normalized by it, as columns
    const Tensor W = priv_stack_rows(unreduced, picked).abs_sum_rows().diag();
    const Tensor normalized = picked.matmul(W.pinv());
    // 4. the directions of the parallelotope of least volume
    const Tensor P = aux_directions(normalized, G_.detach().matrix_transpose(), dim(),
                                    filter_length1, filter_length2);
    // 5. the picked generators in the box of those directions, scaled back by W
    const Tensor box = priv_box_in_directions(P, normalized).matmul(W);
    // 6. after the generators that stay
    return priv_kept_and_box(*this, unreduced, box);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
