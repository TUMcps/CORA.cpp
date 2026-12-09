// dominant_directions - n generators whose parallelotope tightly encloses the zonotope
//
// Both filter lengths are cut to the number of nonzero generators. A singular P scores infinity and
// the first subset wins a tie; the columns come in the order of the length filter. Not for a batch;
// fewer than n nonzero generators raise degenerate_set.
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
// See also: reduce, interval

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/dominantDirections.m
// CORA: contSet/@zonotope/private/priv_lengthFilter.m
// CORA: contSet/@zonotope/private/priv_generatorVolumeFilter.m
// CORA: contSet/@zonotope/private/priv_volumeFilter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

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
        CORA_FAIL(Error::degenerate_set, "dominant_directions: " + std::to_string(count) +
                                             " nonzero generators span "
                                             "fewer than the " +
                                             std::to_string(n) + " dimensions of the zonotope");
    }
    return G;
}


// Volumes -----------------------------------------------------------------------------------------

/// The volume of P box(P^-1 Z) up to the factor 2^n, for the matrices P (B, n, n): infinity if P is
/// singular.
Tensor aux_volumes(const Tensor &P, const Tensor &G) {
    const int64_t n = P.shape().back();
    const Tensor singular_values = P.svd()[1]; // (B, n, 1), descending
    const Tensor tolerance = singular_values.slice(-2, 0, 1) * (double(n) * machine_eps(P.dtype()));
    const Tensor singular = singular_values.slice(-2, n - 1, n).less_equal(tolerance);
    const Tensor radius = P.inv().matmul(G).abs_sum(); // the interval of P^-1 Z, (B, n, 1)
    const Tensor volume = priv_abs_det(P).multiply(radius.prod(-2, true));
    return Tensor::where(singular,
                         volume.full_like(volume.shape(), std::numeric_limits<double>::infinity()),
                         volume);
}


// Steps -------------------------------------------------------------------------------------------

/// The indices of the longest generators of G (n, m), longest first (priv_lengthFilter): at most
/// `length` of them.
Tensor aux_longest_generators(const Tensor &G, int length) {
    const int64_t count = G.shape().back();
    const int64_t keep = std::min<int64_t>(length, count);
    const Tensor lengths = G.vector_norm(Tensor::Norm::two, -2).reshape({count});
    return lengths.topk(keep).second;
}

/// The n-subsets of the generators `longest` (priv_generatorVolumeFilter), as rows (number, n) of
/// indices into G.
Tensor aux_subsets(const Tensor &longest, int64_t n) {
    const std::vector<int64_t> subsets =
        Combinations(longest.size(0), n).next(std::numeric_limits<int64_t>::max());
    const int64_t number = int64_t(subsets.size()) / n;
    return longest.take(subsets, 0).reshape({number, n});
}

/// The indices of the `length` subsets of largest |det| among the candidates (number, n, n); at
/// most as many as there are generators.
Tensor aux_largest_volumes(const Tensor &candidates, int length, int64_t count) {
    const int64_t number = candidates.shape()[0];
    const int64_t shortlist = std::min<int64_t>({length, count, number});
    const Tensor volume = priv_abs_det(candidates).reshape({number});
    return volume.topk(shortlist).second;
}

/// The subset of the shortlist `best` of least volume (priv_volumeFilter): a tie goes to the first;
/// the indices of the n generators.
Tensor aux_least_volume(const Tensor &members, const Tensor &candidates, const Tensor &best,
                        const Tensor &G) {
    const Tensor scores = aux_volumes(candidates.take(best, 0), G).reshape({best.size(0)});
    return members.take(best, 0).take(scores.argmin(0, true), 0).reshape({members.shape()[1]});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::dominant_directions are wrong.
void aux_check_inputs(std::optional<int> length1, std::optional<int> length2, const Tensor &G) {
    const int64_t n = G.shape().back();
    const int filter_length1 = length1.value_or(int(n) + 5);
    const int filter_length2 = length2.value_or(int(n) + 3);
    if (!(filter_length1 >= 1 && filter_length2 >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "dominant_directions: the filter lengths must be at least 1, got " +
                      std::to_string(filter_length1) + " and " + std::to_string(filter_length2));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("dominant_directions: the choice of generators is made per zonotope; "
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
    const Tensor longest = aux_longest_generators(Gd, filter_length1);
    // 6. subsets of n of them
    const Tensor members = aux_subsets(longest, dim());
    // 7. the generators of each subset as a matrix
    const Tensor candidates = priv_column_subsets(Gd, members);
    // 8. the subsets of largest volume
    const Tensor best = aux_largest_volumes(candidates, filter_length2, Gd.shape().back());
    // 9. the one of least volume
    const Tensor chosen = aux_least_volume(members, candidates, best, Gd);
    // 10. directions: its generators
    return G.take(chosen, -1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
