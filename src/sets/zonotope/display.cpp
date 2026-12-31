// display - the fields of a zonotope: its center and its generators
//
// The center c (batch..., n) and the generators G (batch..., m, n), one per row, as Zonotope(c, G)
// takes them; MATLAB's zonotope(c, G) has them as columns. A matrix zonotope (center (r, c),
// generators (m, r, c)) is built by Zonotope::matrix and has no MATLAB form here (MATLAB's
// matZonotope), nor has a batch.
//
// Syntax:
//           std::string text = Z.display();
//           std::cout << Z;
//           Record r = Z.record();
//
// Inputs:
//           Z - a zonotope
//
// Outputs:
//           text - the block "Zonotope (dimension 2, 3 generators):", the center and the generators
//           r - the class, the summary and the fields center and generators
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@zonotope/display.m
// CORA: contSet/@zonotope/getPrintSetInfo.m
// CORA: matrixSet/@matZonotope/display.m
// CORA: matrixSet/@matZonotope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Zonotope::record_impl() const {
    // 1. a matrix zonotope is built by Zonotope::matrix; MATLAB's zonotope takes one vector set
    const bool matrix = elem_rank_ == 2, batch = c_.ndim() > elem_rank_;
    const std::vector<int64_t> shape = c_.shape();
    // 2. the elements: the dimension, or the shape of the matrices
    const std::string elements = matrix ? dims_text({shape.end() - 2, shape.end()}) + " matrices"
                                        : "dimension " + std::to_string(dim()) + shape_note();
    // 3. result: the center and the generators, the generators as columns in MATLAB
    return Record{.type = "Zonotope",
                  .summary = elements + ", " + counted(nr_generators(), "generator") +
                             batch_text(shape, elem_rank_),
                  .fields = {{"center", c_}, {"generators", G_, RecordField::transposed}},
                  .factory = matrix ? "matrix" : "",
                  .matlab = matrix || batch ? "" : "zonotope",
                  .variable = "Z"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
