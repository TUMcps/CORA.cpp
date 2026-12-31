// compact - the constrained zonotope without redundant constraint rows and generators
//
// Method "zeros" and "all" drop the constraint rows 0 = 0 and the generators that are zero in G and
// in A; only exact zeros count. A batch drops what every member drops. Method "aligned" returns the
// set as it is.
//
// Syntax:
//           cZres = cz.compact();
//           cZres = cz.compact(method);
//           cZres = cz.compact(method, tol);
//
// Inputs:
//           cz - constrained zonotope
//           method - what is dropped (optional):
//             "zeros" (default)   zero constraint rows and zero generators
//             "all"               the same as "zeros": the constrained zonotope has one algorithm
//             "aligned"           nothing
//           tol - only checked, the zeros are exact; optional, default: the repository tolerance
//
// Outputs:
//           cZres - the same set with fewer rows and generators
//
// Guarantee: exact
//
// See also: Zonotope::compact, intersect
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/con_zonotope/private/priv.h"

#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::compact are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const std::string &method) {
    check_tol(tol_arg, c.dtype());
    if (!(method == "zeros" || method == "all" || method == "aligned")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'zeros', 'all' or 'aligned', got '" + method + "'");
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
    return with_shape_of(priv_compact(*this), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
