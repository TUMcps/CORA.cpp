// resolve - a polynomial zonotope with factors set to values
//
// The factors ids take the values x, one factor after the other in ascending order of the
// identifier, by get_subset: every dependent generator is scaled by the power of the value, the
// factors leave, the generators that no longer depend on a factor join the center, and equal
// exponents merge. A set that is left without generators is a point, returned as a polynomial
// zonotope.
//
// Syntax:
//           S = pZ.resolve(x);
//           S = pZ.resolve(x, ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           x - the value of each factor in ids (k), in the order of ids; only the value of the
//             smallest identifier may lie outside [-1, 1] (Error::wrong_value)
//           ids - distinct identifiers of the set, as many as entries of x (Error::wrong_value
//             otherwise); optional, default: all of them, in the order of the set
//
// Outputs:
//           S - the set over the other factors, which keep their order
//
// See also: get_subset, subs

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/resolve.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The identifiers in ascending order and the matching entries of x (undefined if there are none).
struct Ascending {
    std::vector<int64_t> id;
    Tensor x;
};

/// The factors in ascending order of their identifier, each value with its identifier.
Ascending aux_ascending(const std::vector<int64_t> &id, const Tensor &x) {
    std::vector<std::size_t> order(id.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        order[k] = k;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return id[a] < id[b]; });
    Ascending out;
    std::vector<Tensor> sorted_x;
    for (const std::size_t k : order) {
        out.id.push_back(id[k]);
        sorted_x.push_back(x.slice(-1, int64_t(k), int64_t(k) + 1));
    }
    if (!sorted_x.empty()) {
        out.x = Tensor::concat(sorted_x, -1);
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::resolve are wrong.
void aux_check_inputs(const Tensor &x, const std::vector<int64_t> &id,
                      const std::vector<int64_t> &id_) {
    if (!(x.ndim() == 1 && x.shape()[0] == int64_t(id.size()))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the length of ids should match the length of x"));
    }
    if (!(std::set<int64_t>(id.begin(), id.end()).size() == id.size() &&
          std::all_of(id.begin(), id.end(),
                      [&](int64_t v) { return priv_find_id(id_, v) >= 0; }))) {
        CORA_FAIL(Error::wrong_value, std::string("invalid ids"));
    }
    // checked here as get_subset's checks are off inside resolve: the substitutions after the
    // first (the smallest identifier) are proven for values in [-1, 1] only
    const auto first = std::min_element(id.begin(), id.end());
    for (std::size_t k = 0; k < id.size(); ++k) {
        if (k != std::size_t(first - id.begin()) &&
            !(std::abs(x.slice(-1, int64_t(k), int64_t(k) + 1).item()) <= 1.0)) {
            CORA_FAIL(Error::wrong_value, std::string("several factors take values in [-1, 1] "
                                                      "only; the first may lie outside"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::resolve(const Tensor &x,
                                   const std::optional<std::vector<int64_t>> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, ids ? *ids : id_, id_);
    }

    // 1. the identifiers to resolve
    const std::vector<int64_t> id = ids ? *ids : id_;
    // 2. the factors in ascending order of their identifier
    const Ascending sorted = aux_ascending(id, x);
    // 3. no factor: the set as it is
    if (sorted.id.empty()) {
        return get_subset({}, x);
    }
    // 4. each factor scaled in turn as get_subset does
    return get_subset(sorted.id, sorted.x);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
