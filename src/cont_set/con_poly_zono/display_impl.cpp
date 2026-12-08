// display_impl - the text that shows a constrained polynomial zonotope
//
// One line with the dimension and the numbers of dependent generators, factors, independent
// generators, constraints and monomials.
//
// Syntax:
//           text = cPZ.display_impl();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           text - the line "constrained polynomial zonotope of dimension n: ..."
//
// See also: zonotope

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/con_poly_zono/con_poly_zono.h"

#include <cmath>
#include <sstream>
#include <string>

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
