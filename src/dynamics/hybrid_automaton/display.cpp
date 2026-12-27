// display - the record of a hybrid automaton
//
// The name and the locations.
//
// Syntax:
//           HA.record();
//           std::cout << HA;
//
// Inputs:
//           HA - a hybrid automaton
//
// Outputs:
//           -
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record HybridAutomaton::record() const {
    // check inputs
    InputChecks checks;

    // 1. the name, then every location in full
    std::vector<RecordField> fields = {{"name", name_}};
    // 2. every location as a nested record
    for (std::size_t i = 0; i < locations_.size(); ++i) {
        // the location as a nested record
        fields.push_back({"location " + std::to_string(i),
                          std::make_shared<const Record>(locations_[i].record())});
    }
    // 3. result: name and locations
    return Record{.type = "HybridAutomaton",
                  .summary = "'" + name_ + "', " + counted(dim(), "state") + ", " +
                             counted(int64_t(locations_.size()), "location"),
                  .fields = fields,
                  .variable = "HA",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
