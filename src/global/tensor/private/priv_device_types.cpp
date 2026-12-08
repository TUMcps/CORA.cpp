// priv_device_types - a helper of the functions of Tensor that several files share
//
// The names of the device types: "cpu" and "cuda" are the built-in values of Device::Type, a
// backend makes the others by name, and the value is the index in the table. One mutex guards it.
//
// See also: priv_device_types.h

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_device_types.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The table of names, the index being the value of the type.
struct Names {
    std::mutex mutex;
    std::vector<std::string> list{"cpu", "cuda"};
};

/// The table, made on first use and never destroyed: a device name may be asked for while the
/// program ends, as the backend registry's table.
Names &aux_names() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see above
    static Names &names = *new Names;
    return names;
}

/// Whether a name is made of letters, digits and '_' and starts with a letter.
bool aux_valid(const std::string &name) {
    if (name.empty() ||
        !((name[0] >= 'a' && name[0] <= 'z') || (name[0] >= 'A' && name[0] <= 'Z'))) {
        return false;
    }
    for (const char c : name) {
        const bool ok =
            (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        if (!ok) {
            return false;
        }
    }
    return true;
}

/// The type called `name`, none if no backend made it. The mutex is held.
std::optional<Device::Type> aux_find(const Names &names, const std::string &name) {
    for (std::size_t i = 0; i < names.list.size(); ++i) {
        if (names.list[i] == name) {
            return static_cast<Device::Type>(i);
        }
    }
    return std::nullopt;
}

/// A new type called `name`; the mutex is held.
Device::Type aux_add(Names &names, const std::string &name) {
    if (!aux_valid(name)) {
        CORA_FAIL(Error::wrong_value, "device_type: '" + name +
                                          "' is no name; use letters, digits and '_', starting "
                                          "with a letter");
    }
    if (names.list.size() >= 256) {
        CORA_FAIL(Error::not_supported, "device_type: at most 256 device types");
    }
    names.list.push_back(name);
    return static_cast<Device::Type>(names.list.size() - 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The device type called `name`, made if `create` and it is new; none if it is not there.
std::optional<Device::Type> priv_device_type(const std::string &name, bool create) {
    // 1. the table is locked
    Names &names = aux_names();
    const std::lock_guard<std::mutex> lock(names.mutex);
    // 2. the type of the name, if there is one
    const std::optional<Device::Type> found = aux_find(names, name);
    // 3. else a new one, if asked for
    return found || !create ? found : std::optional<Device::Type>(aux_add(names, name));
}

/// The name of a device type, "device#<value>" for a value that no backend made.
std::string priv_device_type_name(Device::Type type) {
    // 1. the table is locked
    Names &names = aux_names();
    const std::lock_guard<std::mutex> lock(names.mutex);
    // 2. the name of the value, or the value itself where nobody made it
    const auto value = static_cast<std::size_t>(type);
    return value < names.list.size() ? names.list[value] : "device#" + std::to_string(value);
}

/// The names of all device types, "cpu" and "cuda" first.
std::vector<std::string> priv_device_type_names() {
    // 1. the table is locked
    Names &names = aux_names();
    const std::lock_guard<std::mutex> lock(names.mutex);
    // 2. a copy of the names
    return names.list;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
