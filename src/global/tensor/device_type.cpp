// device_type - the device type of a name, made on its first use
//
// A backend defines the device types of its own by name: "npu", "toy". The same name gives the same
// Device::Type in every call and every thread, "cpu" and "cuda" give Type::cpu and Type::cuda. A
// Device holds the type as one byte, so comparing and copying devices stays as cheap as before; at
// most 256 types exist. A name is made of letters, digits and '_' and starts with a letter.
//
// Syntax:
//           type = device_type(name);
//
// Inputs:
//           name - the name of the device type; any string of letters, digits and '_'
//
// Outputs:
//           type - the device type of the name
//
// See also: parse_device, Device, register_backend

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: devices by name replace the two device types of the backends

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_device_types.h"

#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

Device::Type device_type(const std::string &name) {
    // 1. the type of the name, made if it is new
    return *priv_device_type(name, true);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
