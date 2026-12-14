// display - the fields of a polygon: the vertices of its outline
//
// The vertices V (p, 2) of the outline, one per row (NaN rows between regions), as Polygon(V) takes
// them; MATLAB's polygon(V) has them as columns. The convex pieces that the outline is cut into are
// counted in the summary.
//
// Syntax:
//           std::string text = pgon.display();
//           std::cout << pgon;
//           Record r = pgon.record();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           text - the block "Polygon (4 vertices, 1 piece):" and the vertices
//           r - the class, the summary and the field V
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/display.m
// CORA: contSet/@polygon/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Polygon::record_impl() const {
    // 1. the outline
    const Tensor V = vertices();
    // 2. result: the vertices of the outline, as columns in MATLAB
    return Record{.type = "Polygon",
                  .summary = counted(V.size(0), "vertex", "vertices") + ", " +
                             counted(num_pieces(), "piece"),
                  .fields = {{"V", V, RecordField::transposed}},
                  .matlab = "polygon",
                  .variable = "pgon"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
