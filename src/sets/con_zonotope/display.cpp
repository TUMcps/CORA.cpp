// display - the fields of a constrained zonotope: center, generators, constraints
//
// The center c (batch..., n), the generators G (batch..., m, n), one per row, and the constraints
// A x = b on the factors, A (q, m) and b (q), as ConZonotope(c, G, A, b) takes them (without
// constraints: ConZonotope(c, G)); MATLAB's conZonotope(c, G, A, b) has the generators as columns.
// A batch has no MATLAB form.
//
// Syntax:
//           std::string text = cZ.display();
//           std::cout << cZ;
//           Record r = cZ.record();
//
// Inputs:
//           cZ - a constrained zonotope
//
// Outputs:
//           text - the block "ConZonotope (dimension 2, 3 generators, 1 constraint):"
//           r - the class, the summary and the fields c, G, A and b
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@conZonotope/display.m
// CORA: contSet/@conZonotope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/con_zonotope/con_zonotope.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record ConZonotope::record_impl() const {
    // 1. the number of constraints; none: no A and b
    const int64_t q = A().defined() && A().ndim() >= 2 ? A().size(-2) : 0;
    const bool batch = c_.ndim() > 1;
    // 2. result: center, generators and the constraints (if any); MATLAB's generators as columns
    return Record{.type = "ConZonotope",
                  .summary = "dimension " + std::to_string(dim()) + shape_note() + ", " +
                             counted(nr_generators(), "generator") + ", " +
                             counted(q, "constraint") + batch_text(c_.shape(), 1),
                  .fields = {{"c", c_},
                             {"G", G_, RecordField::transposed},
                             {"A", q > 0 ? RecordValue(A()) : RecordValue()},
                             {"b", q > 0 ? RecordValue(b()) : RecordValue()}},
                  .matlab = batch ? "" : "conZonotope",
                  .variable = "cz"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
