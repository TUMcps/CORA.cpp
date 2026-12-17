// compact - a polynomial zonotope in canonical form: no constant generator, no unused factor
//
// The generators whose exponents are all 0 are constants and move to the center. The factors that
// no generator uses leave the exponents and the identifiers. The constructor of the result merges
// the generators of equal exponents and drops those that are zero. The set does not change.
//
// Syntax:
//           S = pZ.compact();
//           S = pZ.compact(method);
//           S = pZ.compact(method, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           method - which generators go (optional):
//             "all" (default)   the constants, the zero generators, the unused factors and the
//                               merged equal exponents; any other string is Error::no_specific_alg
//           tol - checked and unused; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           S - the same set, center (n), dependent generators (h', n), independent generators (q',
//             n)
//
// See also: compact_gens, reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/compact_.m
// CORA: contSet/@polyZonotope/private/priv_removeZeroExponents.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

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
    check_tol(tol, c.dtype());
    if (!(!method || *method == "all")) {
        CORA_FAIL(Error::no_specific_alg,
                  "a polynomial zonotope has the method 'all' only, got '" + *method + "'");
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
