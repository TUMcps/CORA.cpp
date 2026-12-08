// priv_device_types - a helper of the functions of Tensor that several files share
//
// See also: priv_device_types.cpp

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <optional>
#include <string>
#include <vector>

namespace cora {

/// The device type called `name`, made if `create` and it is new; none if it is not there.
std::optional<Device::Type> priv_device_type(const std::string &name, bool create);

/// The name of a device type, "device#<value>" for a value that no backend made.
std::string priv_device_type_name(Device::Type type);

/// The names of all device types, "cpu" and "cuda" first.
std::vector<std::string> priv_device_type_names();

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
