// compact - fewer rows and generators for the same constrained zonotope, as CORA's compact_
//
// "zeros" and "all" drop the constraint rows 0 = 0 and the generators that are zero in G and in
// A; "aligned" leaves the set as it is.
//
// Syntax:
//           cZres = cz.compact();
//           cZres = cz.compact("all");
//           cZres = cz.compact("all", tol);
//
// Inputs:
//           method - "zeros" (default), "all" or "aligned"
//           tol - checked only (CORA's compact_ drops exact zeros); default: the repository one
//
// Outputs:
//           cZres - the set without them; a batch drops what every member drops
//
// See also: Zonotope::compact, intersect
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::compact are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const std::string &method) {
    check_tol(tol_arg, c.dtype(), "compact");
    if (!(method == "zeros" || method == "all" || method == "aligned")) {
        CORA_FAIL(Error::wrong_value,
                  "compact: the method must be 'zeros', 'all' or 'aligned', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::compact(const std::optional<std::string> &method_arg, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, method_arg.value_or("zeros"));
    }

    // 1. the method
    const std::string method = method_arg.value_or("zeros");
    // 2. aligned: the set as it is
    if (method == "aligned") {
        return *this;
    }
    // 3. 'all' is 'zeros' in CORA
    return priv_compact(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
