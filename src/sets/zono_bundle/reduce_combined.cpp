// reduce_combined - one zonotope around a zonotope bundle
//
// The result is a parallelotope in n directions around the intersection of the members, bounded by
// their boxes (no linear program). "methC" takes the n longest generators of all members.
// "volume" searches: of the generators normalized by the box of the bundle the longest, of their
// n-subsets those of largest |det|, and of those the subset whose parallelotope has the least
// volume. Not a batch.
//
// Syntax:
//           Z = bundle.reduce_combined();
//           Z = bundle.reduce_combined(method);
//           Z = bundle.reduce_combined("volume", filter_length1);
//           Z = bundle.reduce_combined("volume", filter_length1, filter_length2);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           method - the method (optional):
//             "methC" (default)   the longest generators as directions
//             "volume"            the directions of the least volume found
//           filter_length1 - how many of the longest generators "volume" combines, at least n;
//             optional, default n + 8
//           filter_length2 - how many subsets of largest |det| it tries, at least 1; optional,
//             default n + 3
//
// Outputs:
//           Z - a zonotope of dimension n with n generators that holds the bundle
//
// Guarantee: outer
//
// Gradients:
//           through the centers and generators; the choice and the inverse of the directions are
//           constants
//
// Failure behavior:
//           another method or too small a filter raises Error::wrong_value, a batch
//           Error::not_supported
//
// See also: reduce, shrink, zonotope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/reduceCombined.m
// CORA: contSet/@zonoBundle/private/priv_reduceMethC.m
// CORA: contSet/@zonoBundle/private/priv_lengthFilter.m
// CORA: contSet/@zonoBundle/private/priv_generatorVolumeFilter.m
// CORA: contSet/@zonoBundle/private/priv_volumeFilter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of all members (h, n).
Tensor aux_all_generators(const std::vector<Zonotope> &members) {
    std::vector<Tensor> generators;
    generators.reserve(members.size());
    for (const Zonotope &Z : members) {
        generators.push_back(Z.generators());
    }
    return Tensor::concat(generators, 0);
}

/// The widths of the box of the intersection of the members, 1 where it has none.
Tensor aux_widths(const std::vector<Zonotope> &members) {
    const Interval first = members.front().interval();
    Tensor lower = first.inf(), upper = first.sup();
    for (const Zonotope &Z : members) {
        const Interval box = Z.interval();
        lower = lower.maximum(box.inf());
        upper = upper.minimum(box.sup());
    }
    const Tensor width = (upper - lower).detach();
    return Tensor::where(width.greater(width.zeros_like()), width,
                         width.full_like(width.shape(), 1.0));
}

/// The parallelotope around the intersection of the members of least volume among the directions
/// that the filters keep.
Zonotope aux_least_volume(const std::vector<Zonotope> &members, int length1, int length2) {
    const Tensor G = aux_all_generators(members);
    const int64_t h = G.shape()[0], n = G.shape()[1];
    // fewer generators than dimensions leave nothing to choose
    if (h < n) {
        return priv_enclosing_parallelotope(members, priv_longest_rows(G));
    }
    // 1. the longest normalized generators, and their subsets of largest |det|
    const Tensor Gn = G.divide(aux_widths(members)).detach().matrix_transpose();
    const Tensor subsets = priv_subsets(priv_longest_generators(Gn, length1), n);
    const Tensor best =
        priv_largest_volumes(priv_column_subsets(Gn, subsets), length2, subsets.size(0));
    // 2. of those the parallelotope of least volume, a tie to the first
    std::optional<Zonotope> least;
    double volume = std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < best.size(0); ++i) {
        std::vector<int64_t> picked;
        for (const double j : subsets.take(best.slice(0, i, i + 1), 0).data()) {
            picked.push_back(int64_t(j));
        }
        const Zonotope next = priv_enclosing_parallelotope(members, G.take(picked, -2));
        const double size = next.volume().item();
        if (!least || size < volume) {
            least = next;
            volume = size;
        }
    }
    return *least;
}

/// Raises if the inputs of ZonoBundle::reduce_combined are wrong.
void aux_check_inputs(const ZonoBundle &self, const std::string &method, std::optional<int> length1,
                      std::optional<int> length2) {
    if (!(method == "methC" || method == "volume")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'methC' or 'volume', got '" + method + "'");
    }
    if ((length1 && !(*length1 >= self.dim())) || (length2 && !(*length2 >= 1))) {
        CORA_FAIL(Error::wrong_value,
                  "the filter lengths must be at least " + std::to_string(self.dim()) + " and 1");
    }
    priv_check_batch(self.zonotopes().front().center().expand_dims(-1));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope ZonoBundle::reduce_combined(const std::string &method, std::optional<int> filter_length1,
                                     std::optional<int> filter_length2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, filter_length1, filter_length2);
    }

    // 1. the directions of the least volume that the filters find
    if (method == "volume") {
        const int n = int(dim());
        return aux_least_volume(Z_, filter_length1.value_or(n + 8), filter_length2.value_or(n + 3));
    }
    // 2. else the parallelotope in the directions of the longest generators of all members
    return priv_enclosing_parallelotope(Z_, priv_longest_rows(aux_all_generators(Z_)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
