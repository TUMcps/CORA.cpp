// display - the fields of a capsule: its center, its generator and its radius
//
// The center c and the generator g (batch..., n) and the radius r, a number (a tensor (batch...)
// for a batch), as Capsule(c, g, r) and MATLAB's capsule(c, g, r) take them; a batch has no MATLAB
// form.
//
// Syntax:
//           std::string text = C.display();
//           std::cout << C;
//           Record r = C.record();
//
// Inputs:
//           C - a capsule
//
// Outputs:
//           text - the block "Capsule (dimension 2):", the center, the generator and the radius
//           r - the class, the summary and the fields c, g and r
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@capsule/display.m
// CORA: contSet/@capsule/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/capsule/capsule.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Capsule::record_impl() const {
    // 1. a batch has no MATLAB form; the radius of one capsule is a number
    const bool batch = c_.ndim() > 1;
    const RecordValue radius = batch ? RecordValue(r_) : RecordValue(r_.item());
    // 2. result: the center, the generator and the radius
    return Record{.type = "Capsule",
                  .summary = "dimension " + std::to_string(dim()) + batch_text(c_.shape(), 1),
                  .fields = {{"c", c_}, {"g", g_}, {"r", radius}},
                  .matlab = batch ? "" : "capsule",
                  .variable = "C"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
