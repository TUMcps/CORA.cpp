// reduce_meth_e - parallelotopes that contain a zonotope, by Method E of Kopetzki et al.
//
// The nonzero generators are filtered (the n + 8 longest, of their n-subsets the n + 3 of largest
// |det|, at least `intersections`), and the `intersections` subsets P whose parallelotope
// P box(P^-1 Z) has the least volume give one parallelotope each. Every parallelotope contains the
// zonotope, so does their intersection; each has n generators. Not a batch.
//
// Syntax:
//           Zreds = Z.reduce_meth_e();
//           Zreds = Z.reduce_meth_e(intersections);
//
// Inputs:
//           Z - a zonotope of dimension n
//           intersections - how many parallelotopes are returned, at least 1; optional, default 1
//
// Outputs:
//           Zreds - the parallelotopes, each a zonotope that contains Z, the one of least volume
//             first
//
// Guarantee: outer
//
// See also: reduce, reduce_meth_a, dominant_directions
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethE.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The subsets of n generators of least volume, one per row (intersections, n): of the nonzero
/// generators Gnz, the longest, the subsets of largest |det|, then those of least parallelotope.
Tensor aux_subsets_of_least_volume(const Tensor &Gnz, const Tensor &Gz, int intersections) {
    // 1. the nonzero generators as columns, the choice is made on detached values
    const Tensor G = Gnz.detach().matrix_transpose();
    const int64_t count = G.shape()[1], n = G.shape()[0];
    // 2. the lengths of the filters: the second at least the number of parallelotopes
    const int length1 = int(std::min<int64_t>(n + 8, count));
    const int length2 = n + 3 > count ? int(count) : std::max<int>(int(n) + 3, intersections);
    // 3. the longest generators, the subsets of largest |det|
    const Tensor members = priv_subsets(priv_longest_generators(G, length1), n);
    const Tensor candidates = priv_column_subsets(G, members);
    const Tensor best = priv_largest_volumes(candidates, length2, count);
    // 4. the subsets of least volume, one parallelotope each
    const Tensor chosen =
        priv_least_volume(members, candidates, best, Gz.detach().matrix_transpose(), intersections);
    // 5. there must be as many as asked for
    if (chosen.shape()[0] < intersections) {
        CORA_FAIL(Error::wrong_value, "only " + std::to_string(chosen.shape()[0]) +
                                          " parallelotopes can be formed, not " +
                                          std::to_string(intersections));
    }
    return chosen;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_meth_e are wrong.
void aux_check_inputs(const Tensor &G, int intersections, int64_t n) {
    if (!(intersections >= 1)) {
        CORA_FAIL(Error::wrong_value, "the number of parallelotopes must be at least 1, got " +
                                          std::to_string(intersections));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
    if (!(priv_nonzero_generators(G).shape()[0] >= n)) {
        CORA_FAIL(Error::degenerate_set,
                  std::string("the nonzero generators span fewer than the ") + std::to_string(n) +
                      " dimensions");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Zonotope> Zonotope::reduce_meth_e(int intersections) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, intersections, dim());
    }

    // 1. the subsets of least volume
    const Tensor Gnz = priv_nonzero_generators(G_);
    const int64_t n = dim();
    const Tensor chosen = aux_subsets_of_least_volume(Gnz, G_, intersections);
    // 2. the parallelotopes
    std::vector<Zonotope> out;
    // 3. each is P box(P^-1 Z)
    for (int64_t i = 0; i < chosen.shape()[0]; ++i) {
        // 3.a the generators of the subset
        const Tensor P = Gnz.matrix_transpose().take(chosen.slice(0, i, i + 1).reshape({n}), -1);
        // 3.b the box of Z in their directions
        const Zonotope box = with_tensor_shape(*this, {}).linear_map(P.inv()).box();
        out.push_back(with_shape_of(box.linear_map(P), *this));
    }
    // 4. all of them
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
