// dominant_directions - n generators whose parallelotope tightly encloses the zonotope
//
// Both filter lengths are cut to the number of nonzero generators. A singular P scores infinity and
// the first subset wins a tie; the columns come in the order of the length filter. Not for a batch;
// fewer than n nonzero generators, or a singular choice (short filters), raise degenerate_set.
//
// Syntax:
//           S = Z.dominant_directions();
//           S = Z.dominant_directions(filter_length1);
//           S = Z.dominant_directions(filter_length1, filter_length2);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           filter_length1 - how many of the longest generators are considered; optional, default n
//             + 5
//           filter_length2 - how many n-subsets of largest |det| are scored; optional, default n +
//             3
//
// Outputs:
//           S - the columns of the subset P for which P box(P^-1 Z) has the least volume (n, n)
//
// See also: reduce, box

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/dominantDirections.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of the zonotope that are not zero.
Tensor aux_nonzero_generators(const Tensor &G) {
    const Tensor values = G.detach();
    const Tensor present =
        values.not_equal(values.zeros_like()).any(-2).reshape({G.shape().back()});
    return priv_select_generators(G, present.nonzero(), -1);
}

/// The nonzero generators of the zonotope as columns (n, count); they must span the n
/// dimensions.
Tensor aux_spanning_generators(const Tensor &G_rows, int64_t n) {
    const Tensor G = aux_nonzero_generators(G_rows.matrix_transpose());
    const int64_t count = G.shape().back();
    if (!(count >= n)) {
        CORA_FAIL(Error::degenerate_set, std::to_string(count) +
                                             " nonzero generators span "
                                             "fewer than the " +
                                             std::to_string(n) + " dimensions of the zonotope");
    }
    return G;
}

/// The chosen generators (n, n); raises if they do not span: every shortlisted subset was
/// singular.
Tensor aux_basis(const Tensor &G, const Tensor &chosen, int64_t n) {
    Tensor basis = G.take(chosen, -1);
    if (basis.detach().matrix_rank() < n) {
        CORA_FAIL(Error::degenerate_set, "every shortlisted subset of generators is singular; "
                                         "longer filters keep more subsets");
    }
    return basis;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::dominant_directions are wrong.
void aux_check_inputs(std::optional<int> length1, std::optional<int> length2, const Tensor &G) {
    const int64_t n = G.shape().back();
    const int filter_length1 = length1.value_or(int(n) + 5);
    const int filter_length2 = length2.value_or(int(n) + 3);
    if (!(filter_length1 >= 1 && filter_length2 >= 1)) {
        CORA_FAIL(Error::wrong_value, "the filter lengths must be at least 1, got " +
                                          std::to_string(filter_length1) + " and " +
                                          std::to_string(filter_length2));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the choice of generators is made per zonotope; "
                              "it supports a single zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::dominant_directions(std::optional<int> length1, std::optional<int> length2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(length1, length2, G_);
    }

    // 1. how many of the longest generators are kept
    const int filter_length1 = length1.value_or(int(dim()) + 5);
    // 2. how many of the subsets of largest volume are kept
    const int filter_length2 = length2.value_or(int(dim()) + 3);
    // 3. the nonzero generators, columns (the result takes them, with gradients)
    const Tensor G = aux_spanning_generators(G_, dim());
    // 4. the choice is made on detached values
    const Tensor Gd = G.detach();
    // 5. the longest generators
    const Tensor longest = priv_longest_generators(Gd, filter_length1);
    // 6. subsets of n of them
    const Tensor members = priv_subsets(longest, dim());
    // 7. the generators of each subset as a matrix
    const Tensor candidates = priv_column_subsets(Gd, members);
    // 8. the subsets of largest volume
    const Tensor best = priv_largest_volumes(candidates, filter_length2, Gd.shape().back());
    // 9. the one of least volume
    const Tensor chosen =
        priv_least_volume(members, candidates, best, Gd, 1).reshape({members.shape()[1]});
    // 10. directions: its generators, which must span
    return aux_basis(G, chosen, dim());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
