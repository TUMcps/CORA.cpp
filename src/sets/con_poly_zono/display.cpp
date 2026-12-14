// display - the fields of a constrained polynomial zonotope
//
// The center c (n), the dependent generators G (h, n), one per row, their exponents E (one row of p
// per generator), the constraints A mu_EC = b on the factors, A (m, q) and b (m) with the exponents
// EC of the q monomials (one row of p each), the independent generators GI (r, n) and the
// identifiers id (p), as ConPolyZono(c, G, E, A, b, EC, GI, id) takes them; Python takes E and EC
// as columns, MATLAB's conPolyZono(c, G, E, A, b, EC, GI, id) the generators too.
//
// Syntax:
//           std::string text = cPZ.display();
//           std::cout << cPZ;
//           Record r = cPZ.record();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope
//
// Outputs:
//           text - the block "ConPolyZono (dimension 2, 3 dependent generators, ...):"
//           r - the class, the summary and the fields c, G, E, A, b, EC, GI and id
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@conPolyZono/display.m
// CORA: contSet/@conPolyZono/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record ConPolyZono::record_impl() const {
    // 1. the exponents and the identifiers are integers; Python and MATLAB take E and EC as columns
    constexpr unsigned exponent =
        RecordField::integer | RecordField::transposed | RecordField::python_transposed;
    const int64_t p = poly_.num_factors();
    // 2. result: the polynomial zonotope, then its constraints
    return Record{.type = "ConPolyZono",
                  .summary = "dimension " + std::to_string(dim()) + ", " +
                             counted(poly_.num_dependent(), "dependent generator") + ", " +
                             counted(cons_.num_rows(), "constraint") + ", " + counted(p, "factor"),
                  .fields = {{"c", poly_.center()},
                             {"G", poly_.generators(), RecordField::transposed},
                             {"E", integer_rows(poly_.exponents(), p), exponent},
                             {"A", cons_.A()},
                             {"b", cons_.b()},
                             {"EC", integer_rows(cons_.exponents(), p), exponent},
                             {"GI", poly_.independent_generators(), RecordField::transposed},
                             {"id", integer_list(poly_.ids()), RecordField::integer}},
                  .matlab = "conPolyZono",
                  .variable = "cpz"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
