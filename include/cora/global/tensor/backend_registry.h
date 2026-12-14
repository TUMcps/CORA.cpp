// backend_registry - register a backend of Tensor by name, and list the registered ones
//
// A backend makes the tensors of one library and implements their operations (docs/backend.md).
// Registering gives it a name, by which `backend("name")`, `BackendScope`, `set_default_backend`
// and $CORACPP_BACKEND select it, and an id, which every tensor of the backend carries and the
// operand checks compare. The built-in backends eigen, lean and torch (id 2, reserved also without
// libtorch, where only register_torch_backend fills it: torch's tensors by another route, the
// Python package's backend written in Python) are registered the same way when the registry is
// first used: the linker cannot drop them, and no initialization order matters. A name does not
// start with a digit. The backend is made from the spec after the name, split into device and
// options (the constructor of B, or the factory); the registry then sets its name() and id(), which
// its tensors carry (Tensor::Impl::backend). A taken name is an error unless `replace` is set,
// which gives the new backend a new id: tensors of the old one keep working but never mix with the
// new one's. The registry is never destroyed, and all its functions are thread-safe.
//
// Syntax:
//           id = register_backend<B>(name);
//           id = register_backend<B>(name, doc);
//           id = register_backend<B>(name, doc, replace);
//           id = register_backend(name, factory);
//           id = register_backend(name, factory, doc);
//           id = register_backend(name, factory, doc, replace);
//           id = register_torch_backend(factory, doc);
//           list = backends();
//           name = backend_name_of(id);
//
// Inputs:
//           B - the class of the backend, made from a BackendSpec, or without arguments if it has
//             neither device nor options
//           name - the name of the backend: any string of letters, digits, '_', '-' and '.'
//           factory - makes the backend of a spec, where B does not do: gets device and options
//           doc - what the backend is, for the list: a description, its devices and its options
//           replace - whether a taken name is replaced; optional, default: false
//           id - the id of a registration
//
// Outputs:
//           id - the id of the backend, 0 to 255
//           list - the registered backends in the order of their ids, replaced ones left out
//           name - the name that an id was registered under
//
// See also: backend, BackendScope, set_default_backend, tensor

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace cora {

/// The spec of a backend after its name, split: "cuda:1,tf32" of "torch:cuda:1,tf32".
struct BackendSpec {
    /// The device after the colon ("cuda:1"); empty if the spec names none.
    std::string device;
    /// The options after the first comma, one entry each ("tf32"); empty if the spec has none.
    std::vector<std::string> options;
};

/// Makes the backend of a spec; raises Error::wrong_value for a device or an option it does not
/// know. It runs without any lock of the registry, once per spec unless the name is replaced.
using BackendFactory = std::function<std::shared_ptr<Tensor::Backend>(const BackendSpec &)>;

/// What a backend says about itself, as far as it is known.
struct BackendDoc {
    /// One line: what the backend is.
    std::string description;
    /// The devices that a spec may name ("cpu", "cuda", "cuda:<i>"); empty if it has none or they
    /// are not known.
    std::vector<std::string> devices;
    /// The options that a spec may carry ("tf32"); empty if it has none.
    std::vector<std::string> options;
};

/// One entry of the list of registered backends.
struct BackendInfo : BackendDoc {
    /// The name of the backend.
    std::string name;
    /// The id of the backend in its tensors.
    uint8_t id = 0;
    /// Whether the library registers the backend (eigen, lean, torch), so it cannot be replaced.
    bool built_in = false;
};

/// Registers a backend under `name` and returns its id. A taken name raises Error::wrong_value
/// unless `replace` is set; a built-in name cannot be replaced. Replacing gives the name a new id,
/// and tensors of the old backend keep the old one (see the description of the file).
uint8_t register_backend(const std::string &name, BackendFactory factory,
                         const BackendDoc &doc = {}, bool replace = false);

/// Registers torch's tensors in a build without libtorch, by another route (the Python package's
/// torch backend, written in Python): the factory takes the reserved name "torch" and id 2. Raises
/// Error::wrong_value where libtorch is built in or torch was registered before.
uint8_t register_torch_backend(BackendFactory factory, const BackendDoc &doc = {});

/// The registered backends in the order of their ids.
std::vector<BackendInfo> backends();

/// Registers the class B as `name`: the backend of a spec is made by `B(spec)` if B has such a
/// constructor, else by `B()`, and then a device or an option in the spec is an error.
template <class B>
uint8_t register_backend(const std::string &name, const BackendDoc &doc = {},
                         bool replace = false) {
    return register_backend(
        name,
        [name](const BackendSpec &spec) -> std::shared_ptr<Tensor::Backend> {
            if constexpr (std::is_constructible_v<B, const BackendSpec &>) {
                return std::make_shared<B>(spec);
            } else {
                if (!spec.device.empty() || !spec.options.empty()) {
                    CORA_FAIL(Error::wrong_value,
                              "the backend '" + name + "' has no device or options");
                }
                return std::make_shared<B>();
            }
        },
        doc, replace);
}

/// The name that the backend of an id is registered under: "eigen" for backend_id::eigen,
/// "<name> (replaced)" for a replaced backend, "unregistered backend" for an id nobody has.
const char *backend_name_of(uint8_t id);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
