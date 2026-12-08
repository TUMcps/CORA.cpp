// sum - the sum of polynomial zonotopes over shared factors
//
// Equal identifiers are one factor in all summands. The generators and exponents join over the
// sorted union of the identifiers, the columns in the order of this set, then the list, and the
// constructor merges equal exponents. The center is the center of this set plus the centers of the
// list added from the last entry to the first. CORA adds the center of the first list entry once
// per entry and places the exponents of the later sets by the union of only two identifier lists
// (docs/cora-differences.md); this sum is the correct one.
//
// Syntax:
//           S = pZ.sum(list);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           list - polynomial zonotopes of dimension n, a list (Error::dimension_mismatch
//             otherwise)
//
// Outputs:
//           S - the sum, a subset of the Minkowski sum: the exact_plus of all of them
//
// See also: exact_plus, plus

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/sum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The identifiers of all summands, sorted.
std::vector<int64_t> aux_all_ids(const PolyZonotope &first, const std::vector<PolyZonotope> &list) {
    std::vector<int64_t> id = first.ids();
    for (const PolyZonotope &S : list) {
        id = priv_merge_ids(id, S.ids()).id;
    }
    return id;
}

/// The exponents of all summands over the identifiers `id`, one after the other.
Exponents aux_all_exponents(const PolyZonotope &first, const std::vector<PolyZonotope> &list,
                            const std::vector<int64_t> &id) {
    const auto extended = [&](const PolyZonotope &S) {
        return priv_extend_exponents(S.exponents(), priv_merge_ids(id, S.ids()).position2,
                                     id.size());
    };
    Exponents E = extended(first);
    for (const PolyZonotope &S : list) {
        const Exponents Ej = extended(S);
        E.insert(E.end(), Ej.begin(), Ej.end());
    }
    return E;
}

/// The generators of all summands stacked, the ones `part` returns (dependent or independent).
template <class Part>
Tensor aux_stack(const PolyZonotope &first, const std::vector<PolyZonotope> &list, Part part) {
    std::vector<Tensor> G = {part(first)};
    for (const PolyZonotope &S : list) {
        G.push_back(part(S));
    }
    return Tensor::concat(G, -2);
}

/// The center of the sum: the centers of the list nested to the right.
Tensor aux_center_sum(const Tensor &c, const std::vector<PolyZonotope> &list) {
    Tensor c_sum;
    for (std::size_t j = list.size(); j-- > 0;) {
        c_sum = c_sum.defined() ? list[j].center() + c_sum : list[j].center();
    }
    return c_sum.defined() ? c + c_sum : c;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::sum are wrong.
void aux_check_inputs(const PolyZonotope &self, const std::vector<PolyZonotope> &list) {
    for (const PolyZonotope &S : list) {
        if (!(S.dim() == self.dim())) {
            CORA_FAIL(Error::dimension_mismatch, "sum: the sets differ in dimension, " +
                                                     std::to_string(self.dim()) + " and " +
                                                     std::to_string(S.dim()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::sum(const std::vector<PolyZonotope> &list) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, list);
    }

    // 1. the identifiers of all summands
    std::vector<int64_t> id = aux_all_ids(*this, list);
    // 2. their exponents over these
    Exponents E = aux_all_exponents(*this, list, id);
    // 3. the dependent generators
    const Tensor G = aux_stack(*this, list, [](const PolyZonotope &S) { return S.generators(); });
    // 4. the independent generators
    const Tensor GI =
        aux_stack(*this, list, [](const PolyZonotope &S) { return S.independent_generators(); });
    // 5. the set
    return {aux_center_sum(c_, list), G, GI, std::move(E), std::move(id)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
