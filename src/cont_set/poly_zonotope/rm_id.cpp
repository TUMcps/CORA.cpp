// rm_id - a polynomial zonotope without some of its factors
//
// The rows of the factors leave the exponent matrix, so the factors are fixed to 1 in every
// generator; the generators that then have equal exponents are added.
//
// Syntax:
//           S = pZ.rm_id(ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           ids - the identifiers to remove (Error::wrong_value if the set lacks one)
//
// Outputs:
//           S - the set over the remaining identifiers
//
// See also: restore_id, get_subset

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/rmId.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The positions of the factors that are not in ids.
std::vector<std::size_t> aux_remaining(const std::vector<int64_t> &id,
                                       const std::vector<int64_t> &ids) {
    std::vector<std::size_t> keep;
    for (std::size_t i = 0; i < id.size(); ++i) {
        if (std::find(ids.begin(), ids.end(), id[i]) == ids.end()) {
            keep.push_back(i);
        }
    }
    return keep;
}

/// The identifiers at the positions keep.
std::vector<int64_t> aux_remaining_ids(const std::vector<int64_t> &id,
                                       const std::vector<std::size_t> &keep) {
    std::vector<int64_t> out;
    out.reserve(keep.size());
    for (const std::size_t i : keep) {
        out.push_back(id[i]);
    }
    return out;
}

/// The exponents of every generator restricted to the factors at the positions keep.
Exponents aux_remaining_exponents(const Exponents &E, const std::vector<std::size_t> &keep) {
    Exponents out;
    out.reserve(E.size());
    for (const std::vector<int> &col : E) {
        std::vector<int> kept;
        kept.reserve(keep.size());
        for (const std::size_t i : keep) {
            kept.push_back(col[i]);
        }
        out.push_back(std::move(kept));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::rm_id are wrong.
void aux_check_inputs(const std::vector<int64_t> &ids, const std::vector<int64_t> &id) {
    if (!(std::all_of(ids.begin(), ids.end(),
                      [&](int64_t v) { return priv_find_id(id, v) >= 0; }))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("rm_id: ids must only contain identifiers of the set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::rm_id(const std::vector<int64_t> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(ids, id_);
    }

    // 1. the factors that stay
    const std::vector<std::size_t> keep = aux_remaining(id_, ids);
    // 2. their identifiers
    std::vector<int64_t> id = aux_remaining_ids(id_, keep);
    // 3. the remaining exponents of each generator
    const Exponents E = aux_remaining_exponents(E_, keep);
    // 4. equal exponent columns merged
    MergedColumns merged = priv_merge_columns(G_, E);
    // 5. the set
    return {c_, std::move(merged.G), GI_, std::move(merged.E), std::move(id), detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
