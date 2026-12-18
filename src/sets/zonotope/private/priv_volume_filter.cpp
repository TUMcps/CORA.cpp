// priv_volume_filter - the choice of n generators whose parallelotope encloses a zonotope tightly
//
// The longest generators, the n-subsets among them of largest |det|, and of these the one whose
// parallelotope P box(P^-1 Z) has the least volume; a singular P scores infinity, a tie goes to
// the first. The volume is given up to the factor 2^n. The choice is made on detached values.
//
// Syntax:
//           Tensor longest = priv_longest_generators(G, length);
//           Tensor members = priv_subsets(longest, n);
//           Tensor best = priv_largest_volumes(candidates, length, count);
//           Tensor scores = priv_volume_scores(P, G);
//           Tensor chosen = priv_least_volume(members, candidates, best, G, picks);
//
// Inputs:
//           G - the generators of the zonotope as columns (n, m)
//           length - how many to keep
//           longest - indices into the columns of G
//           n - the size of a subset
//           candidates - the matrices of the subsets (number, n, n)
//           count - the number of generators
//           P - matrices (B, n, n)
//           members - the subsets as rows (number, n) of column indices
//           best - the indices of the shortlisted subsets
//           picks - how many subsets are returned
//
// Outputs:
//           longest - the indices of the longest generators, longest first
//           members - all n-subsets of them, one per row
//           best - the `length` subsets of largest |det|
//           scores - the volumes of the parallelotopes (B)
//           chosen - the `picks` shortlisted subsets of least volume, one per row (picks, n)
//
// See also: dominant_directions, reduce_meth_e

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_lengthFilter.m
// CORA: contSet/@zonotope/private/priv_generatorVolumeFilter.m
// CORA: contSet/@zonotope/private/priv_volumeFilter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_volume_scores(const Tensor &P, const Tensor &G) {
    // 1. the singular values, descending
    const int64_t n = P.shape().back();
    const Tensor singular_values = P.svd()[1];
    // 2. a matrix is singular if its smallest is within the tolerance of the largest
    const Tensor tolerance = singular_values.slice(-2, 0, 1) * (double(n) * machine_eps(P.dtype()));
    const Tensor singular = singular_values.slice(-2, n - 1, n).less_equal(tolerance);
    // 3. the box of P^-1 Z
    const Tensor radius = P.inv().matmul(G).abs_sum();
    // 4. the volume, infinity where P is singular
    const Tensor volume = priv_abs_det(P).multiply(radius.prod(-2, true));
    return Tensor::where(singular,
                         volume.full_like(volume.shape(), std::numeric_limits<double>::infinity()),
                         volume);
}

Tensor priv_longest_generators(const Tensor &G, int length) {
    // 1. how many are kept
    const int64_t count = G.shape().back();
    const int64_t keep = std::min<int64_t>(length, count);
    // 2. the lengths
    const Tensor lengths = G.vector_norm(Tensor::Norm::two, -2).reshape({count});
    // 3. the indices of the longest
    return lengths.topk(keep).second;
}

Tensor priv_subsets(const Tensor &longest, int64_t n) {
    // 1. the n-subsets in lexicographic order
    const std::vector<int64_t> subsets =
        Combinations(longest.size(0), n).next(std::numeric_limits<int64_t>::max());
    // 2. one per row
    const int64_t number = int64_t(subsets.size()) / n;
    return longest.take(subsets, 0).reshape({number, n});
}

Tensor priv_largest_volumes(const Tensor &candidates, int length, int64_t count) {
    // 1. how many are kept
    const int64_t number = candidates.shape()[0];
    const int64_t shortlist = std::min<int64_t>({length, count, number});
    // 2. the |det| of each
    const Tensor volume = priv_abs_det(candidates).reshape({number});
    // 3. the largest
    return volume.topk(shortlist).second;
}

Tensor priv_least_volume(const Tensor &members, const Tensor &candidates, const Tensor &best,
                         const Tensor &G, int64_t picks) {
    // 1. the volume of each shortlisted subset
    const Tensor scores = priv_volume_scores(candidates.take(best, 0), G).reshape({best.size(0)});
    // 2. the order of the picks: the least volume first, a tie to the first
    const Tensor order = picks == 1 ? scores.argmin(0, true) : scores.argsort(0, false);
    const Tensor first =
        picks == 1 ? order : order.slice(0, 0, std::min<int64_t>(picks, best.size(0)));
    // 3. their members
    return members.take(best, 0).take(first, 0).reshape({first.numel(), members.shape()[1]});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
