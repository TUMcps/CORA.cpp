// display - the fields of a road and of a traffic scenario
//
// Syntax:
//           std::string text = R.display();
//           Record r = R.record();
//           std::string text = s.display();
//           Record r = s.record();
//
// Inputs:
//           R - a road
//           s - a traffic scenario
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
#include "cora/dynamics/road/scenario.h"
#include "cora/global/settings.h"

#include <cstdint>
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

Record Scenario::record() const {
    // check inputs
    InputChecks checks;

    // 1. the numbers of the parts
    return Record{.type = "Scenario",
                  .summary = std::to_string(static_obstacles.size()) + " static and " +
                             std::to_string(dynamic_obstacles.size()) + " dynamic obstacle sets",
                  .fields = {{"lanes", int64_t(lanes.size())},
                             {"shallows", int64_t(shallows.size())},
                             {"goals", int64_t(goals.size())},
                             {"time_step", time_step}},
                  .printable = false};
}

std::string Scenario::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
