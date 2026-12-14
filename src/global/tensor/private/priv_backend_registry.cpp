// priv_backend_registry - a helper of the functions of Tensor that several files share
//
// The table of the registered backends: one entry per registration, the id being its index. The
// built-in backends are added when the table is first used, from here, so the linker keeps them and
// no initialization order matters; id 2 is torch's also in a build without libtorch. One mutex
// guards the table, which is never destroyed: a backend that holds a Python object must not be
// destroyed after the interpreter has ended, and other static objects may still use a backend.
// A factory runs outside the mutex (a Python backend takes the GIL there), so two threads that
// ask for a spec at once may both make it; the first to finish wins, the other's is dropped. The
// names follow the rules of every registry (cora/global/registry.h: valid, built in, taken,
// unknown with the closest name), so that cora.choices(cora.backend) and help list them.
//
// See also: priv_backend_registry.h, cora/global/registry.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       08-December-2026
// Last update:   14-December-2026
//                09-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_backend_registry.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif
#include "cora/global/error.h"
#include "cora/global/registry.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The owner of the names of the backends: the function `backend`.
Owner aux_owner() { return Owner{typeid(void), "", "backend"}; }

/// What the registry of the backends says about itself on the page help("register").
RegistryDoc aux_doc() {
    return {"a backend of the tensors: their storage and arithmetic",
            "  class MyBackend(cora.ArrayApiBackend): ...\n"
            "  cora.register_backend(\"mine\", MyBackend)\n"
            "  cora.backend(\"mine\")",
            "  struct MyBackend : Tensor::Backend { ... };\n"
            "  cora::register_backend<MyBackend>(\"mine\");\n"
            "  cora::BackendScope scope(\"mine\");"};
}

/// The names of the backends with the rules of every registry (registry.h): valid, taken,
/// built-in and unknown names. The table below keeps what only backends have: ids, the backends
/// made by spec and the retired ones. Made once, never destroyed.
Registry<uint8_t> &aux_names_registry() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see registry.h
    static Registry<uint8_t> &names = *new Registry<uint8_t>("spec", "backend", aux_doc());
    return names;
}

/// What the tables of choices show of a backend: its description, devices and options.
MethodDoc aux_method_doc(const BackendDoc &doc, bool built_in) {
    MethodDoc out;
    out.description = doc.description;
    out.source = built_in ? "" : "C++";
    std::string devices, options;
    for (const std::string &d : doc.devices) {
        devices += (devices.empty() ? "" : ", ") + d;
    }
    for (const std::string &o : doc.options) {
        options += (options.empty() ? "" : ", ") + o;
    }
    if (!devices.empty()) {
        out.options.push_back(
            {"device", "str", "the device after the colon of the spec", devices, {}, ""});
    }
    if (!options.empty()) {
        out.options.push_back(
            {"options", "list[str]", "the options after the commas of the spec", options, {}, ""});
    }
    return out;
}

/// One registration.
struct Entry {
    /// The name, and the name once the registration is replaced; both fixed, so that pointers to
    /// them stay valid.
    std::string name, replaced_name;
    /// What the backend says about itself.
    BackendDoc doc;
    /// Makes the backend of a spec.
    BackendFactory factory;
    /// Whether the library registered it.
    bool built_in = false;
    /// Whether the name still leads to it.
    bool live = true;
    /// Whether its backends allow threads of the library (Backend::allows_threads).
    bool threads = true;
};

/// The table: entries by id, the live names, the backends made by spec and the ones retired.
struct Table {
    std::mutex mutex;
    std::deque<Entry> entries;
    std::map<std::string, uint8_t> live;
    std::map<std::string, std::shared_ptr<const Tensor::Backend>> made;
    std::vector<std::shared_ptr<const Tensor::Backend>> retired;

    /// The library's backends, in the order of backend_id.
    Table() {
        add("eigen", [](const BackendSpec &spec) { return eigen_backend(spec); }, eigen_doc());
        add("lean", [](const BackendSpec &spec) { return lean_backend(spec); }, lean_doc());
#ifdef CORACPP_TORCH
        add("torch", [](const BackendSpec &spec) { return torch_backend(spec); }, torch_doc());
#else
        // id 2 stays torch's, and the name stays reserved, so that nothing else is taken for it
        add("torch", BackendFactory(), BackendDoc());
        entries.back().live = false;
        entries.back().replaced_name = "torch (not in this build)";
        live.erase("torch");
#endif
        for (std::size_t id = 0; id < entries.size(); ++id) {
            entries[id].built_in = true;
            if (entries[id].live) {
                aux_names_registry().add_built_in(aux_owner(), entries[id].name,
                                                  static_cast<uint8_t>(id),
                                                  aux_method_doc(entries[id].doc, true));
            }
        }
    }

    /// Appends a registration, and changes nothing if there is no room; the mutex is held, or the
    /// table is being made.
    uint8_t add(const std::string &name, BackendFactory factory, const BackendDoc &doc) {
        if (entries.size() >= 256) {
            CORA_FAIL(Error::not_supported, "at most 256 backends, replaced ones included");
        }
        const auto id = static_cast<uint8_t>(entries.size());
        entries.push_back({name, name + " (replaced)", doc, std::move(factory), false, true});
        live[name] = id;
        return id;
    }
};

/// The table, made on first use and never destroyed.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see the file's description
    static Table &table = *new Table;
    return table;
}

/// The error of an unknown name: the registry's, with the closest name and the names there are,
/// and a note if this build has no torch. The mutex is held.
std::string aux_unknown(const Table &table, const std::string &name) {
    std::string out = aux_names_registry().unknown(aux_owner(), name);
    if (!table.live.contains("torch")) {
        out += " (this build has no libtorch, so no torch)";
    }
    return out;
}

/// The name of a spec, and in `rest` the device and options after it.
std::string aux_split(const std::string &spec, BackendSpec &rest) {
    const std::size_t comma = spec.find(',');
    const std::string head = spec.substr(0, comma);
    const std::size_t colon = head.find(':');
    if (colon != std::string::npos) {
        rest.device = head.substr(colon + 1);
    }
    const std::string option = comma == std::string::npos ? "" : spec.substr(comma + 1);
    for (std::size_t at = 0; !option.empty() && at <= option.size();) {
        const std::size_t end = std::min(option.find(',', at), option.size());
        rest.options.push_back(option.substr(at, end - at));
        at = end + 1;
    }
    return head.substr(0, colon);
}

/// The factory of a live name, with its id; an unknown name raises the error that lists the names.
std::pair<uint8_t, BackendFactory> aux_factory(Table &table, const std::string &name) {
    const std::lock_guard<std::mutex> lock(table.mutex);
    const auto found = table.live.find(name);
    if (found == table.live.end()) {
        CORA_FAIL(Error::wrong_value, aux_unknown(table, name));
    }
    return {found->second, table.entries[found->second].factory};
}

/// The backend that a spec was made into before, none if it was not.
const Tensor::Backend *aux_known(Table &table, const std::string &spec) {
    const std::lock_guard<std::mutex> lock(table.mutex);
    const auto made = table.made.find(spec);
    return made == table.made.end() ? nullptr : made->second.get();
}

/// Refuses a name the library keeps though the registry does not list it (torch in a build without
/// libtorch), and a registration beyond 256 ids. The mutex is held.
void aux_refuse_reserved(const Table &table, const std::string &name) {
    const bool reserved = std::any_of(table.entries.begin(), table.entries.end(),
                                      [&](const Entry &e) { return e.built_in && e.name == name; });
    if (reserved) {
        CORA_FAIL(Error::wrong_value,
                  "the backend '" + name + "' is built in and cannot be replaced");
    }
    if (table.entries.size() >= 256) {
        CORA_FAIL(Error::not_supported, "at most 256 backends, replaced ones included");
    }
}

/// Retires the registration `id` of `name`: the backends made from it stay alive for the tensors,
/// scopes and defaults that hold them, and no spec leads to them any more. The mutex is held.
void aux_retire(Table &table, uint8_t id, const std::string &name) {
    table.entries[id].live = false;
    for (auto it = table.made.begin(); it != table.made.end();) {
        if (it->first.substr(0, it->first.find_first_of(":,")) == name) {
            table.retired.push_back(it->second);
            it = table.made.erase(it);
        } else {
            ++it;
        }
    }
}

/// Raises Error::wrong_value for a factory that cannot be registered (the registry checks the
/// name).
void aux_check_registration(const std::string &name, const BackendFactory &factory) {
    if (!factory) {
        CORA_FAIL(Error::wrong_value, "the backend '" + name + "' has no factory");
    }
}

/// The backend of a spec, made by the factory of its name outside the lock and kept: the first
/// made for the spec wins, and one made for a name that was replaced meanwhile is dropped.
const Tensor::Backend &aux_make(Table &table, const std::string &spec) {
    BackendSpec rest;
    const std::string name = aux_split(spec, rest);
    for (;;) {
        const auto [id, factory] = aux_factory(table, name);
        std::shared_ptr<Tensor::Backend> made = factory(rest);
        if (!made) {
            CORA_FAIL(Error::wrong_value,
                      "backend '" + name + "': the factory returned no backend");
        }
        PrivBackendAccess::identify(*made, id, name);
        const std::lock_guard<std::mutex> lock(table.mutex);
        const auto earlier = table.made.find(spec);
        if (earlier != table.made.end()) {
            return *earlier->second;
        }
        if (table.entries[id].live) {
            table.entries[id].threads = made->allows_threads();
            return *table.made.emplace(spec, std::move(made)).first->second;
        }
        table.retired.push_back(std::move(made));
    }
}

/// Fills the reserved entry of torch with a factory and makes its name live, as a built-in
/// backend's; raises Error::wrong_value if the entry has one (libtorch, or an earlier call). The
/// mutex is held.
void aux_fill_torch(Table &table, BackendFactory factory, const BackendDoc &doc) {
    Entry &torch = table.entries[backend_id::torch];
    if (torch.factory) {
        CORA_FAIL(Error::wrong_value, "the backend 'torch' is registered already (libtorch is "
                                      "built in, or torch was registered before)");
    }
    torch.factory = std::move(factory);
    torch.doc = doc;
    torch.live = true;
    table.live["torch"] = backend_id::torch;
    aux_names_registry().add_built_in(aux_owner(), "torch", backend_id::torch,
                                      aux_method_doc(doc, true));
}

/// The entry of a registration as the list shows it.
BackendInfo aux_info(const Entry &e, std::size_t id) {
    BackendInfo info;
    static_cast<BackendDoc &>(info) = e.doc;
    info.name = e.name;
    info.id = static_cast<uint8_t>(id);
    info.built_in = e.built_in;
    return info;
}

/// The live entries in the order of their ids.
std::vector<BackendInfo> aux_live(const Table &table) {
    std::vector<BackendInfo> list;
    for (std::size_t id = 0; id < table.entries.size(); ++id) {
        if (table.entries[id].live) {
            list.push_back(aux_info(table.entries[id], id));
        }
    }
    return list;
}

/// The name of a live entry, the retired name of a replaced one, none for an id nobody has.
const char *aux_name(const Table &table, uint8_t id) {
    if (id >= table.entries.size()) {
        return "unregistered backend";
    }
    const Entry &e = table.entries[id];
    return e.live ? e.name.c_str() : e.replaced_name.c_str();
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Registration ------------------------------------------------------------------------------------

/// Adds a backend to the registry; the checks of register_backend.
uint8_t priv_register_backend(const std::string &name, BackendFactory factory,
                              const BackendDoc &doc, bool replace) {
    // 1. the factory must be usable
    aux_check_registration(name, factory);
    // 2. the table is locked while it changes; the names of the library stay theirs
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    aux_refuse_reserved(table, name);
    // 3. the registry checks the name: valid, built in, taken unless replaced
    const auto id = static_cast<uint8_t>(table.entries.size());
    const std::optional<uint8_t> old =
        aux_names_registry().add(aux_owner(), name, id, aux_method_doc(doc, false), replace);
    // 4. the new registration gets the next id
    table.add(name, std::move(factory), doc);
    // 5. the replaced one retires
    if (old) {
        aux_retire(table, *old, name);
    }
    // 6. result
    return id;
}


// Torch without libtorch --------------------------------------------------------------------------

/// Fills torch's reserved id 2 in a build without libtorch; the checks of register_torch_backend.
uint8_t priv_register_torch(BackendFactory factory, const BackendDoc &doc) {
    // 1. the factory must be usable
    aux_check_registration("torch", factory);
    // 2. the table is locked while it changes
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    // 3. only the empty entry of torch is filled, and then live as a built-in backend's
    aux_fill_torch(table, std::move(factory), doc);
    // 4. result
    return backend_id::torch;
}


// Lookup ------------------------------------------------------------------------------------------

/// The backend of a spec name[:device][,option]..., made by its factory on the first request of
/// the spec and kept for the program.
const Tensor::Backend &priv_backend(const std::string &spec) {
    // 1. the usual case: the spec was made before
    Table &table = aux_table();
    const Tensor::Backend *known = aux_known(table, spec);
    // 2. else its factory makes it, outside the lock: a Python backend takes the GIL there
    return known ? *known : aux_make(table, spec);
}


// Listing -----------------------------------------------------------------------------------------

/// The live registrations in the order of their ids.
std::vector<BackendInfo> priv_backends() {
    // 1. the table is locked while it is read
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    // 2. the live entries, by id
    return aux_live(table);
}

/// The name of the registration of an id.
const char *priv_backend_name(uint8_t id) {
    // 1. the table is locked while it is read
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    // 2. the name of the entry
    return aux_name(table, id);
}

/// Whether the backend of an id allows threads; one that nobody made does.
bool priv_backend_threads(uint8_t id) {
    // 1. the table is locked while it is read
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    // 2. the flag of the entry
    return id >= table.entries.size() || table.entries[id].threads;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
