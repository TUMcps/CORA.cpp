// compact - a polynomial zonotope without zero generators and unused factors, as CORA's compact_
//
// The constructor already merges equal exponents and drops zero generators; compact also removes
// the factors that no generator uses (CORA's methods "states" and "exponentMatrix"), and moves
// the generators of exponent 0 to the center.
//
// Syntax:
//           S = pZ.compact();
//           S = pZ.compact("all");
//           S = pZ.compact("all", tol);
//
// Inputs:
//           -
//
// Outputs:
//           S - the same set in canonical form
//
// See also: reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::compact are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &c, const std::optional<std::string> &method) {
    check_tol(tol, c.dtype(), "compact");
    if (!(!method || *method == "all")) {
        CORA_FAIL(Error::no_specific_alg,
                  "compact: a polynomial zonotope has the method 'all' only, got '" + *method +
                      "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::compact(const std::optional<std::string> &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, c_, method);
    }

    // 1. constants into the center
    PolyZonotope folded = priv_fold_constants(*this);
    // 2. exponents
    Exponents E = folded.exponents();
    // 3. identifiers
    std::vector<int64_t> id = folded.ids();
    // 4. drop the unused identifiers
    priv_drop_unused_ids(E, id);
    // 5. the compact set
    return {folded.center(), folded.generators(), folded.independent_generators(), std::move(E),
            std::move(id)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
