// representsa - the representsa of ConPolyZono
//
// Syntax:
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
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of ConPolyZono, split from con_poly_zono.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cmath>
#include <sstream>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::representsa(const std::string &type, Tol tol_arg) const {
    detail::InputChecks checks; // ---
    const double tol = resolve_tol(checks, tol_arg, c().dtype(), "representsa");
    // end of input checks ---

    // a point: no generator in either block
    if (type == "point")
        return generators().shape()[0] == 0 && independent_generators().shape()[0] == 0;
    if (type == "emptySet") {
        // a row without monomials and with b != 0 holds nowhere
        const std::vector<double> rhs = b().data();
        if (cons_.num_monomials() > 0) return false;
        for (const double v : rhs)
            if (std::abs(v) > tol) return true;
        return false;
    }
    CORA_FAIL(Error::not_supported, "representsa: the type \"" + type +
                                        "\" is not supported for a constrained polynomial "
                                        "zonotope (\"point\", \"emptySet\")");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
