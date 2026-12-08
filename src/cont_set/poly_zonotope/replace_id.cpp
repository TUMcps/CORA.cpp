// replace_id - a polynomial zonotope with renamed factors
//
// The identifiers old_ids become new_ids. Factors that end up with the same identifier are one
// factor, whose exponents are the sums of the merged ones; the factors stay in the order of the
// first occurrence of their identifier. Without old_ids all identifiers are renamed in their order.
//
// Syntax:
//           S = pZ.replace_id(new_ids);
//           S = pZ.replace_id(old_ids, new_ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           old_ids - identifiers of the set, a subset of its identifiers; default: all of them
//           new_ids - the new identifiers, as many as old_ids (Error::wrong_value if the numbers or
//             the identifiers do not fit)
//
// Outputs:
//           S - the renamed set; the same points when the identifiers stay distinct
//
// See also: restore_id, rm_id

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/replaceId.m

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

/// The distinct identifiers in order of first occurrence, and the row each factor goes to.
struct Distinct {
    std::vector<int64_t> id;
    std::vector<std::size_t> row;
};

/// The identifiers with each of old_ids replaced by the entry of new_ids.
std::vector<int64_t> aux_renamed(const std::vector<int64_t> &id,
                                 const std::vector<int64_t> &old_ids,
                                 const std::vector<int64_t> &new_ids) {
    std::vector<int64_t> renamed = id;
    for (std::size_t i = 0; i < old_ids.size(); ++i) {
        renamed[std::size_t(priv_find_id(id, old_ids[i]))] = new_ids[i];
    }
    return renamed;
}

/// The distinct identifiers of the renamed ones and the row each of them goes to.
Distinct aux_distinct(const std::vector<int64_t> &renamed) {
    Distinct out;
    out.row.resize(renamed.size());
    for (std::size_t i = 0; i < renamed.size(); ++i) {
        const int64_t at = priv_find_id(out.id, renamed[i]);
        out.row[i] = at < 0 ? out.id.size() : std::size_t(at);
        if (at < 0) {
            out.id.push_back(renamed[i]);
        }
    }
    return out;
}

/// The exponents over the distinct factors: those of factors that merge add up.
Exponents aux_merged_exponents(const Exponents &E, const std::vector<std::size_t> &row,
                               std::size_t count) {
    Exponents out(E.size(), std::vector<int>(count, 0));
    for (std::size_t j = 0; j < E.size(); ++j) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            out[j][row[i]] += E[j][i];
        }
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::replace_id are wrong.
void aux_check_inputs(const std::vector<int64_t> &old_ids, const std::vector<int64_t> &new_ids,
                      const std::vector<int64_t> &id) {
    if (!(old_ids.size() == new_ids.size() &&
          std::all_of(old_ids.begin(), old_ids.end(),
                      [&](int64_t v) { return priv_find_id(id, v) >= 0; }))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("replace_id: old_ids and new_ids must have the same length, "
                              "and old_ids only identifiers of the set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::replace_id(const std::vector<int64_t> &new_ids) const {
    // check inputs
    InputChecks checks;

    // 1. rename all identifiers
    return replace_id(id_, new_ids);
}

PolyZonotope PolyZonotope::replace_id(const std::vector<int64_t> &old_ids,
                                      const std::vector<int64_t> &new_ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(old_ids, new_ids, id_);
    }

    // 1. the identifiers renamed
    const std::vector<int64_t> renamed = aux_renamed(id_, old_ids, new_ids);
    // 2. the distinct ones and the row each factor goes to
    Distinct distinct = aux_distinct(renamed);
    // 3. the exponents over them
    Exponents E = aux_merged_exponents(E_, distinct.row, distinct.id.size());
    // 4. the set
    return {c_, G_, GI_, std::move(E), std::move(distinct.id), detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
