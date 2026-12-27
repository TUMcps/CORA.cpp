// display - the record of a transition
//
// The guard, the reset map, the target location (0-based) and the synchronization label.
//
// Syntax:
//           transition.record();
//           std::cout << transition;
//
// Inputs:
//           transition - a transition
//
// Outputs:
//           -
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: hybridDynamics/@transition/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/sets/cont_set/cont_set.h"

#include <cstdint>
#include <memory>
#include <string>
#include <variant>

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

Record Transition::record() const {
    // 1. the record of the reset map
    const auto reset = std::make_shared<const Record>(
        std::visit([](const auto &r) { return r.record(); }, reset_));
    // 2. result: guard, reset, target and label
    return Record{.type = "Transition",
                  .summary = "to location " + std::to_string(target_) +
                             (label_.empty() ? "" : " ('" + label_ + "')"),
                  .fields = {{"guard", aux_region(guard_)},
                             {"reset", reset},
                             {"target", std::int64_t(target_)},
                             {"label", label_}},
                  .variable = "trans",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
