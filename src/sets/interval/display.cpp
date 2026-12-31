// display - the fields of an interval: its lower and upper bounds
//
// The bounds inf and sup (batch..., n), as Interval(inf, sup) and MATLAB's interval(inf, sup) take
// them (MATLAB: as columns). An interval matrix (bounds (r, c)) is built by Interval::matrix, the
// empty interval by Interval::empty(n) (MATLAB: interval.empty(n)); a batch has no MATLAB form.
//
// Syntax:
//           std::string text = I.display();
//           std::cout << I;
//           Record r = I.record();
//
// Inputs:
//           I - an interval or an interval matrix
//
// Outputs:
//           text - the block "Interval (dimension 2):" and the bounds
//           r - the class, the summary and the fields inf and sup (n for the empty interval)
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@interval/display.m
// CORA: contSet/@interval/string.m
// CORA: contSet/@interval/jsonencode.m
// CORA: matrixSet/@intervalMatrix/display.m
// CORA: contSet/@interval/getPrintSetInfo.m
// CORA: matrixSet/@intervalMatrix/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Interval::record_impl() const {
    // 1. an interval matrix is built by Interval::matrix; MATLAB takes no batch
    const bool matrix = elem_rank_ == 2, batch = inf_.ndim() > elem_rank_;
    const std::vector<int64_t> shape = inf_.shape();
    // 2. the empty interval: its dimension
    if (!matrix && !batch && is_empty()) {
        return Record{.type = "Interval",
                      .summary = "dimension " + std::to_string(dim()) + ", empty",
                      .fields = {{"n", dim()}},
                      .factory = "empty",
                      .matlab = "interval.empty",
                      .variable = "I"};
    }
    // 3. the elements: the dimension, or the shape of the matrices
    const std::string elements = matrix ? dims_text({shape.end() - 2, shape.end()}) + " matrix"
                                        : "dimension " + std::to_string(dim()) + shape_note();
    // 4. result: the bounds
    return Record{.type = "Interval",
                  .summary = elements + batch_text(shape, elem_rank_),
                  .fields = {{"inf", inf_}, {"sup", sup_}},
                  .factory = matrix ? "matrix" : "",
                  .matlab = batch ? "" : "interval",
                  .variable = "I"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
