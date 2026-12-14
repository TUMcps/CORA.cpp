// display - the fields of a neural-network control system: its plant, its network and its period
//
// The plant x' = f(x, u) (its block), the network that gives the first inputs of the plant, and the
// control period dt over which the output of the network is held. The plant's functions have no
// code, so neither has the system.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//
// Inputs:
//           sys - a neural-network control system
//
// Outputs:
//           text - the block "NeurNetContrSys (2 states, 0 inputs, 2 outputs):", the plant, the
//             network (its layers as a table) and dt
//           r - the class, the summary and the fields plant, nn and dt
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"

#include <memory>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Record NeurNetContrSys::record_impl() const {
    // 1. result: the plant, the network and the control period
    return Record{.type = "NeurNetContrSys",
                  .summary = dims_summary(),
                  .fields = {{"plant", std::make_shared<const Record>(plant_.record())},
                             {"nn", counted(nn_.num_layers(), "layer"), RecordField::derived},
                             {"dt", dt_}},
                  .variable = "sys",
                  .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
