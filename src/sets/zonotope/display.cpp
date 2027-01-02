// display - the fields of a zonotope: its center and its generators
//
// The center c (batch..., n) and the generators G (batch..., m, n), one per row, as Zonotope(c, G)
// takes them; MATLAB's zonotope(c, G) has them as columns. The identifiers of the generators are
// a field id, only where the set has them. A matrix zonotope (center (r, c),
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
//           r - the class, the summary and the fields center, generators and, if set, id
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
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


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The record with the field id if Z has identifiers; MATLAB's zonotope has none.
Record aux_with_ids(Record record, const Zonotope &Z) {
    if (Z.has_ids()) {
        record.fields.push_back({"id", integer_list(Z.ids()), RecordField::integer});
        record.matlab_order = {"center", "generators"};
    }
    return record;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record Zonotope::record_impl() const {
    // 1. a matrix zonotope is built by Zonotope::matrix; MATLAB's zonotope takes one vector set
    const bool matrix = elem_rank_ == 2, batch = c_.ndim() > elem_rank_;
    const std::vector<int64_t> shape = c_.shape();
    // 2. the elements: the dimension, or the shape of the matrices
    const std::string elements = matrix ? dims_text({shape.end() - 2, shape.end()}) + " matrices"
                                        : "dimension " + std::to_string(dim()) + shape_note();
    // 3. result: the center and the generators, the generators as columns in MATLAB
    const Record record{.type = "Zonotope",
                        .summary = elements + ", " + counted(nr_generators(), "generator") +
                                   batch_text(shape, elem_rank_),
                        .fields = {{"center", c_}, {"generators", G_, RecordField::transposed}},
                        .factory = matrix ? "matrix" : "",
                        .matlab = matrix || batch ? "" : "zonotope",
                        .variable = "Z"};
    // 4. with the identifiers if there are any
    return aux_with_ids(record, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
