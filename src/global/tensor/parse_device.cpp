// parse_device - the device of a name: "cpu", "gpu", "cuda:1", or one that a backend made
//
// Reads a device name as Tensor::to and the backends do. The empty name and "cpu" are the CPU,
// "gpu" and "cuda" CUDA device 0, "cuda:<index>" a CUDA device, and "<type>" or "<type>:<index>" a
// device of a type that a backend made with device_type. An unknown name raises Error::wrong_value
// and lists the known types. Whether a backend has the device is for the backend to say.
//
// Syntax:
//           D = parse_device(name);
//
// Inputs:
//           name - the device; any string as the description reads it
//
// Outputs:
//           D - the device
//
// See also: device_type, Tensor::to, Device

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: devices by name replace the two device types of the backends

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_device_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The device of a type and of the index after the colon of "type:index" (0 without one). The
/// index is digits, at most 127 (an int8_t), and the CPU has only 0.
Device aux_device(Device::Type type, const std::string &name, std::size_t colon) {
    const std::string text = colon == std::string::npos ? "0" : name.substr(colon + 1);
    const bool digits = !text.empty() && text.size() <= 3 &&
                        text.find_first_not_of("0123456789") == std::string::npos;
    const int index = digits ? std::atoi(text.c_str()) : -1;
    if (index < 0 || index > 127 || (type == Device::Type::cpu && index != 0)) {
        CORA_FAIL(Error::wrong_value, "CoraTensor: unknown device '" + name +
                                          "'; the index is a number from 0 to 127, none for cpu");
    }
    return {type, static_cast<int8_t>(index)};
}

/// "cpu, gpu, cuda, cuda:<index>, npu:<index>": what parse_device reads.
std::string aux_known() {
    std::string known = "cpu, gpu, cuda, cuda:<index>";
    for (const std::string &name : priv_device_type_names()) {
        if (name != "cpu" && name != "cuda") {
            known += ", " + name + "[:<index>]";
        }
    }
    return known;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Device parse_device(const std::string &name) {
    // 1. the CPU
    if (name.empty() || name == "cpu") {
        return {};
    }
    // 2. CUDA device 0
    if (name == "gpu" || name == "cuda") {
        return {Device::Type::cuda, 0};
    }
    // 3. the type before the colon, if a backend made it
    const std::size_t colon = name.find(':');
    const auto type = priv_device_type(name.substr(0, colon), false);
    // 4. else the error lists the known types
    if (!type) {
        CORA_FAIL(Error::wrong_value,
                  "CoraTensor: unknown device '" + name + "'; use " + aux_known());
    }
    // 5. the device of that type and index
    return aux_device(*type, name, colon);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
