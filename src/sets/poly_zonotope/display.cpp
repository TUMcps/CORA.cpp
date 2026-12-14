// display - the fields of a polynomial zonotope
//
// The center c (n), the dependent generators G (h, n) and the independent ones GI (q, n), one per
// row, the exponents E (one row of p per dependent generator) and the identifiers id (p) of the
// factors, as PolyZonotope(c, G, GI, E, id) takes them; Python takes E as (p, h), MATLAB's
// polyZonotope(c, G, GI, E, id) the generators and the exponents as columns.
//
// Syntax:
//           std::string text = pZ.display();
//           std::cout << pZ;
//           Record r = pZ.record();
//
// Inputs:
//           pZ - a polynomial zonotope
//
// Outputs:
//           text - the block "PolyZonotope (dimension 2, 3 dependent generators, ...):"
//           r - the class, the summary and the fields c, G, GI, E and id
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polyZonotope/display.m
// CORA: contSet/@polyZonotope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record PolyZonotope::record_impl() const {
    // 1. the exponents and the identifiers are integers; Python and MATLAB take E as columns
    constexpr unsigned exponent =
        RecordField::integer | RecordField::transposed | RecordField::python_transposed;
    // 2. result: center, generators, exponents and identifiers
    return Record{.type = "PolyZonotope",
                  .summary = "dimension " + std::to_string(dim()) + ", " +
                             counted(num_dependent(), "dependent generator") + ", " +
                             counted(GI_.size(0), "independent generator") + ", " +
                             counted(num_factors(), "factor"),
                  .fields = {{"c", c_},
                             {"G", G_, RecordField::transposed},
                             {"GI", GI_, RecordField::transposed},
                             {"E", integer_rows(E_, num_factors()), exponent},
                             {"id", integer_list(id_), RecordField::integer}},
                  .matlab = "polyZonotope",
                  .variable = "pz"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
