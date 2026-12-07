// representsa - the representsa of ConPolyZono
//
// Syntax:
//           res = C.representsa(type);
//           res = C.representsa(type, tol_arg);
//
// Inputs:
//           type - a std::string
//           tol_arg - a Tol
//
// Outputs:
//           res - a bool
//
// See also: con_poly_zono

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of ConPolyZono, split from con_poly_zono.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::representsa are wrong.
void aux_check_inputs(const ConPolyZono &self, const Tol &tol_arg) {
    check_tol(tol_arg, self.c().dtype(), "representsa");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, c().dtype());

    // 2. a point: no generator in either block
    if (type == "point") {
        return generators().shape()[0] == 0 && independent_generators().shape()[0] == 0;
    }
    // 3. empty: a constraint row without monomials that cannot hold
    if (type == "emptySet") {
        // a row without monomials and with b != 0 holds nowhere
        const std::vector<double> rhs = b().data();
        if (cons_.num_monomials() > 0) {
            return false;
        }
        for (const double v : rhs) {
            if (std::abs(v) > tol) {
                return true;
            }
        }
        return false;
    }
    // 4. other types are not supported
    CORA_FAIL(Error::not_supported, "representsa: the type \"" + type +
                                        "\" is not supported for a constrained polynomial "
                                        "zonotope (\"point\", \"emptySet\")");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
