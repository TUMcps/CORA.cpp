// priv_backend_registry - a helper of the functions of Tensor that several files share
//
// The table of the registered backends: one entry per registration, the id being its index. The
// built-in backends are added when the table is first used, from here, so the linker keeps them and
// no initialization order matters; id 2 is torch's also in a build without libtorch. One mutex
// guards the table, which is never destroyed: a backend that holds a Python object must not be
// destroyed after the interpreter has ended, and other static objects may still use a backend.
// A factory runs outside the mutex (a Python backend takes the GIL there), so two threads that
// ask for a spec at once may both make it; the first to finish wins, the other's is dropped.
//
// See also: priv_backend_registry.h

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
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
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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
        for (Entry &e : entries) {
            e.built_in = true;
        }
    }

    /// Appends a registration, and changes nothing if there is no room; the mutex is held, or the
    /// table is being made.
    uint8_t add(const std::string &name, BackendFactory factory, const BackendDoc &doc) {
        if (entries.size() >= 256) {
            CORA_FAIL(Error::not_supported,
                      "register_backend: at most 256 backends, replaced ones included");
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

/// Whether a name is made of letters, digits, '_', '-' and '.' and starts with a letter or '_'.
bool aux_valid_name(const std::string &name) {
    if (name.empty() || (name[0] >= '0' && name[0] <= '9')) {
        return false;
    }
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return false;
        }
    }
    return true;
}

/// "eigen, lean, torch": the live names, and a note if this build has no torch.
std::string aux_names(const Table &table) {
    std::string out;
    for (const auto &[name, id] : table.live) {
        out += (out.empty() ? "" : ", ") + name;
    }
#ifndef CORACPP_TORCH
    out += " (this build has no libtorch, so no torch)";
#endif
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
        CORA_FAIL(Error::wrong_value, "no backend '" + name + "'; the registered backends are " +
                                          aux_names(table));
    }
    return {found->second, table.entries[found->second].factory};
}

/// The backend that a spec was made into before, none if it was not.
const Tensor::Backend *aux_known(Table &table, const std::string &spec) {
    const std::lock_guard<std::mutex> lock(table.mutex);
    const auto made = table.made.find(spec);
    return made == table.made.end() ? nullptr : made->second.get();
}

/// Whether the name is taken: never by a built-in or reserved one, by a live one only with
/// `replace`. The mutex is held.
bool aux_taken(const Table &table, const std::string &name, bool replace) {
    const bool reserved = std::any_of(table.entries.begin(), table.entries.end(),
                                      [&](const Entry &e) { return e.built_in && e.name == name; });
    if (reserved) {
        CORA_FAIL(Error::wrong_value,
                  "register_backend: '" + name + "' is built in and cannot be replaced");
    }
    const bool taken = table.live.count(name) != 0;
    if (taken && !replace) {
        CORA_FAIL(Error::wrong_value,
                  "register_backend: the name '" + name + "' is taken; pass replace to replace it");
    }
    return taken;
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

} // namespace


// ===========================================  MAIN  =========================================== //

// Registration ------------------------------------------------------------------------------------

/// Adds a backend to the registry; the checks of register_backend.
uint8_t priv_register_backend(const std::string &name, BackendFactory factory,
                              const BackendDoc &doc, bool replace) {
    // the name and the factory must be usable
    if (!aux_valid_name(name)) {
        CORA_FAIL(
            Error::wrong_value,
            "register_backend: '" + name +
                "' is no name; use letters, digits, '_', '-' and '.', not starting with a digit");
    }
    if (!factory) {
        CORA_FAIL(Error::wrong_value, "register_backend: '" + name + "' has no factory");
    }
    // a taken name is replaced only on request, never a built-in one
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    const bool taken = aux_taken(table, name, replace);
    const uint8_t old = taken ? table.live.at(name) : 0;
    // the new registration gets the next id; if there is no room, the old one stays as it was
    const uint8_t id = table.add(name, std::move(factory), doc);
    if (taken) {
        aux_retire(table, old, name);
    }
    return id;
}


// Lookup ------------------------------------------------------------------------------------------

/// The backend of a spec name[:device][,option]..., made by its factory on the first request of
/// the spec and kept for the program.
const Tensor::Backend &priv_backend(const std::string &spec) {
    // the usual case: the spec was made before
    Table &table = aux_table();
    if (const Tensor::Backend *known = aux_known(table, spec)) {
        return *known;
    }
    // else its factory makes it, outside the lock: a Python backend takes the GIL there
    BackendSpec rest;
    const std::string name = aux_split(spec, rest);
    for (;;) {
        const auto [id, factory] = aux_factory(table, name);
        rest.id = id;
        std::shared_ptr<const Tensor::Backend> made = factory(rest);
        if (!made || made->id() != id) {
            CORA_FAIL(Error::wrong_value, "backend '" + name +
                                              "': the factory returned no backend with the id " +
                                              std::to_string(id) + " of its registration");
        }
        // kept, unless another thread kept one first or the name was replaced meanwhile
        const std::lock_guard<std::mutex> lock(table.mutex);
        const auto earlier = table.made.find(spec);
        if (earlier != table.made.end()) {
            return *earlier->second;
        }
        if (table.entries[id].live) {
            return *table.made.emplace(spec, std::move(made)).first->second;
        }
        table.retired.push_back(std::move(made));
    }
}


// Listing -----------------------------------------------------------------------------------------

/// The live registrations in the order of their ids.
std::vector<BackendInfo> priv_backends() {
    // the live entries, by id
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    std::vector<BackendInfo> list;
    for (std::size_t id = 0; id < table.entries.size(); ++id) {
        const Entry &e = table.entries[id];
        if (e.live) {
            BackendInfo info;
            static_cast<BackendDoc &>(info) = e.doc;
            info.name = e.name;
            info.id = static_cast<uint8_t>(id);
            info.built_in = e.built_in;
            list.push_back(info);
        }
    }
    return list;
}

/// The name of the registration of an id.
const char *priv_backend_name(uint8_t id) {
    // the name of a live entry, the retired one of a replaced entry
    Table &table = aux_table();
    const std::lock_guard<std::mutex> lock(table.mutex);
    if (id >= table.entries.size()) {
        return "unregistered backend";
    }
    const Entry &e = table.entries[id];
    return e.live ? e.name.c_str() : e.replaced_name.c_str();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
