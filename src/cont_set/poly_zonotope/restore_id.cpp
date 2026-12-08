// restore_id - a polynomial zonotope with factors added that it does not use
//
// The identifiers the set lacks get a row of zero exponents at the end, in the order given; the
// set itself does not change. Repeated identifiers are refused.
//
// Syntax:
//           S = pZ.restore_id(ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           ids - the identifiers that the result must have, distinct (Error::wrong_value for a
//             repeated one)
//
// Outputs:
//           S - the same set over the identifiers of pZ followed by the missing ones
//
// See also: rm_id, replace_id

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/restoreId.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::restore_id are wrong.
void aux_check_inputs(const std::vector<int64_t> &ids) {
    if (!(std::set<int64_t>(ids.begin(), ids.end()).size() == ids.size())) {
        CORA_FAIL(Error::wrong_value, std::string("restore_id: ids must not contain duplicates"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::restore_id(const std::vector<int64_t> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(ids);
    }

    // 1. identifiers
    std::vector<int64_t> id = id_;
    // 2. the new ones
    for (const int64_t v : ids) {
        if (priv_find_id(id_, v) < 0) {
            id.push_back(v);
        }
    }
    // 3. zero exponents for the new identifiers in every column
    Exponents E = E_;
    // 4. pad the exponents
    for (std::vector<int> &col : E) {
        col.resize(id.size(), 0);
    }
    // 5. the set
    return {c_, G_, GI_, std::move(E), std::move(id), detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
