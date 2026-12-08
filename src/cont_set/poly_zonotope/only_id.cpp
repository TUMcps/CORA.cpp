// only_id - the part of a polynomial zonotope that depends on given factors
//
// The center and the dependent generators whose exponents vanish outside ids form the first set,
// over the factors ids only. Everything else, the other dependent generators and the independent
// generators, with center 0, is the second set, over all factors. Their sum is the set.
//
// Syntax:
//           [pZ_id, pZ_r] = pZ.only_id(ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           ids - distinct identifiers of the set; Error::wrong_value for a repeated one or one the
//             set lacks
//
// Outputs:
//           pZ_id - the center and the generators of the factors ids alone, without independent
//             generators
//           pZ_r - the remaining generators, the independent ones included, with center 0
//
// See also: rm_id, no_indep

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/onlyId.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The generators of the first part (no factor outside the mask has an exponent) and of the
/// second, and the exponents of the first part over the factors inside the mask.
struct Parts {
    std::vector<int64_t> part, rest;
    Exponents E_in;
};

/// Which of the factors are in ids.
std::vector<bool> aux_inside(const std::vector<int64_t> &id, const std::vector<int64_t> &ids) {
    std::vector<bool> inside(id.size(), false);
    for (std::size_t i = 0; i < id.size(); ++i) {
        inside[i] = std::find(ids.begin(), ids.end(), id[i]) != ids.end();
    }
    return inside;
}

/// The factors inside the mask, in the order of the set.
std::vector<int64_t> aux_inside_ids(const std::vector<int64_t> &id,
                                    const std::vector<bool> &inside) {
    std::vector<int64_t> id_in;
    for (std::size_t i = 0; i < id.size(); ++i) {
        if (inside[i]) {
            id_in.push_back(id[i]);
        }
    }
    return id_in;
}

/// A generator is in the first part if no factor outside the mask has an exponent.
Parts aux_split_generators(const Exponents &E, const std::vector<bool> &inside) {
    Parts out;
    for (std::size_t j = 0; j < E.size(); ++j) {
        bool only = true;
        std::vector<int> col;
        for (std::size_t i = 0; i < inside.size(); ++i) {
            if (inside[i]) {
                col.push_back(E[j][i]);
            } else {
                only = only && E[j][i] == 0;
            }
        }
        if (only) {
            out.part.push_back(int64_t(j));
            out.E_in.push_back(std::move(col));
        } else {
            out.rest.push_back(int64_t(j));
        }
    }
    return out;
}

/// The exponent columns j of E.
Exponents aux_columns(const Exponents &E, const std::vector<int64_t> &columns) {
    Exponents out;
    for (const int64_t j : columns) {
        out.push_back(E[std::size_t(j)]);
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::only_id are wrong.
void aux_check_inputs(const std::vector<int64_t> &ids, const std::vector<int64_t> &id) {
    if (!(std::set<int64_t>(ids.begin(), ids.end()).size() == ids.size())) {
        CORA_FAIL(Error::wrong_value, std::string("only_id: ids must not contain duplicates"));
    }
    if (!(std::all_of(ids.begin(), ids.end(),
                      [&](int64_t v) { return priv_find_id(id, v) >= 0; }))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("only_id: ids must only contain identifiers of the set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<PolyZonotope, PolyZonotope> PolyZonotope::only_id(const std::vector<int64_t> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(ids, id_);
    }

    // 1. which factors are in ids
    const std::vector<bool> inside = aux_inside(id_, ids);
    // 2. their identifiers, in the order of the set
    std::vector<int64_t> id_in = aux_inside_ids(id_, inside);
    // 3. the generators of the first part and of the second
    Parts parts = aux_split_generators(E_, inside);
    // 4. the second part keeps the other generators with their exponents over all factors
    Exponents E_rest = aux_columns(E_, parts.rest);
    // 5. the two parts
    return {PolyZonotope(c_, priv_rows(G_, parts.part), GI_.zeros_like({0, dim()}),
                         std::move(parts.E_in), std::move(id_in)),
            PolyZonotope(c_.zeros_like(), priv_rows(G_, parts.rest), GI_, std::move(E_rest), id_)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
