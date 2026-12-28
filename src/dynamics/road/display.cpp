// display - the fields of a road
//
// Syntax:
//           std::string text = R.display();
//           Record r = R.record();
//
// Inputs:
//           R - a road
//
// Outputs:
//           text - the block
//           r - the class, the summary and the fields
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record Road::record() const {
    // check inputs
    InputChecks checks;

    // 1. the sizes and the path
    return Record{.type = "Road",
                  .summary = std::to_string(nr_of_segments()) + " segments, " +
                             std::to_string(deviations_) + " deviation segments",
                  .fields = {{"width", width_},
                             {"segment_length", segment_length_},
                             {"nr_of_deviations", deviations_},
                             {"points", points()},
                             {"angles", angles()}},
                  .printable = false};
}

std::string Road::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
