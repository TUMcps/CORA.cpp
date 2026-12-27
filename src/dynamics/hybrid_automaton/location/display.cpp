// display - the record of a location
//
// The name, the invariant, the dynamics with their offset c and the transitions.
//
// Syntax:
//           location.record();
//           std::cout << location;
//
// Inputs:
//           location - a location
//
// Outputs:
//           -
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: hybridDynamics/@location/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The record of a region: that of its set.
std::shared_ptr<const Record> aux_region(const Region &region) {
    return std::visit(
        [](const auto &S) {
            return std::make_shared<const Record>(static_cast<const sets::ContSet &>(S).record());
        },
        region);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record Location::record() const {
    // 1. name, invariant, dynamics
    std::vector<RecordField> fields = {
        {"name", name_},
        {"invariant", aux_region(invariant_)},
        {"dynamics", std::make_shared<const Record>(system().record())},
        {"c", c_}};
    // 2. every transition in full
    for (std::size_t i = 0; i < transitions_.size(); ++i) {
        // the transition as a nested record
        fields.push_back({"transition " + std::to_string(i),
                          std::make_shared<const Record>(transitions_[i].record())});
    }
    // 3. result: name, invariant, dynamics and transitions
    return Record{.type = "Location",
                  .summary = "'" + name_ + "', " + counted(dim(), "state") + ", " +
                             counted(int64_t(transitions_.size()), "transition"),
                  .fields = fields,
                  .variable = "loc",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
