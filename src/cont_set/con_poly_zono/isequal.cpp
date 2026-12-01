// isequal - the isequal of ConPolyZono
//
// Syntax:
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a and b have the same shape and agree within tol entry by entry.
bool aux_close(const Tensor &a, const Tensor &b, double tol) {
    if (a.shape() != b.shape()) return false;
    const std::vector<double> x = a.data(), y = b.data();
    for (std::size_t i = 0; i < x.size(); ++i)
        if (!(std::abs(x[i] - y[i]) <= tol)) return false;
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::isequal(const ConPolyZono &S, Tol tol_arg) const {
    detail::InputChecks checks; // ---
    const double tol = resolve_tol(checks, tol_arg, c().dtype(), "isequal");
    // end of input checks ---

    // the structure, then every number, field by field
    if (exponents() != S.exponents() || constraint_exponents() != S.constraint_exponents())
        return false;
    return aux_close(c(), S.c(), tol) && aux_close(generators(), S.generators(), tol) &&
           aux_close(independent_generators(), S.independent_generators(), tol) &&
           aux_close(A(), S.A(), tol) && aux_close(b(), S.b(), tol);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
