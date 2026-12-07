// display_impl - the display_impl of ConPolyZono
//
// Syntax:
//           res = C.display_impl();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::string
//
// See also: con_poly_zono

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of ConPolyZono, split from con_poly_zono.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cmath>
#include <sstream>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::string ConPolyZono::display_impl() const {
    // 1. the text stream
    std::ostringstream out;
    // 2. the counts of the parts, in one line
    out << "constrained polynomial zonotope of dimension " << dim() << ": "
        << generators().shape()[0] << " dependent generators over " << ids().size() << " factors, "
        << independent_generators().shape()[0] << " independent generators, " << cons_.num_rows()
        << " constraints over " << cons_.num_monomials() << " monomials";
    // 3. the text
    return out.str();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
