// isequal - the isequal of ConPolyZono
//
// Syntax:
//           res = C.isequal(S);
//           res = C.isequal(S, tol_arg);
//
// Inputs:
//           S - a ConPolyZono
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
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a and b have the same shape and agree within tol entry by entry.
bool aux_close(const Tensor &a, const Tensor &b, double tol) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const std::vector<double> x = a.data(), y = b.data();
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!(std::abs(x[i] - y[i]) <= tol)) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::isequal are wrong.
void aux_check_inputs(const ConPolyZono &self, const Tol &tol_arg) {
    check_tol(tol_arg, self.c().dtype(), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::isequal(const ConPolyZono &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, c().dtype());

    // 2. the structure must agree
    if (exponents() != S.exponents() || constraint_exponents() != S.constraint_exponents()) {
        return false;
    }
    // 3. every number must agree
    return aux_close(c(), S.c(), tol) && aux_close(generators(), S.generators(), tol) &&
           aux_close(independent_generators(), S.independent_generators(), tol) &&
           aux_close(A(), S.A(), tol) && aux_close(b(), S.b(), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
