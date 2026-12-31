// registry - the rules that every registry of the library shares, written once
//
// A table per registry: the entries in the order of registration, each with its owner, name,
// description, options, source, whether it is built in, and the method without its type. One mutex
// guards a table; it is held only while the table is read or changed, never while a method runs
// (find copies the pointer out). The list of registries and the table of base classes are made on
// first use and never destroyed, like the tables. A name is valid if it is made of letters,
// digits, '_', '-' and '.' and does not start with a digit. A taken name is replaced only with
// `replace`, a built-in one never. A method of an owner is found for the same operation of a
// derived class (declare_base), the nearest base first.
//
// Syntax:
//           RegistryBase base(argument, noun);
//           previous = base.add_entry(owner, name, method, doc, replace, built_in);
//           method = base.find_entry(owner, name);
//           list = base.list(owner);
//           message = base.unknown(owner, name);
//           declare_base(typeid(Derived), typeid(Base));
//
// Inputs:
//           argument - the argument the methods are chosen by, "alg"
//           noun - what the messages call a method, "alg" or "backend"
//           owner - what a method belongs to
//           name - the name of a method
//           method - the method, without its type
//           doc - its description, options and source
//           replace - whether a taken name is replaced
//           built_in - whether the library registers it
//
// Outputs:
//           previous - the method replaced, null if the name was free
//           method - the method of the name, null if there is none
//           list - the entries of the owner and its base classes
//           message - the text of the error for an unknown name
//
// See also: cora/global/registry.h, cora/global/help.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/registry.h"

#include "cora/global/error.h"
#include "cora/global/options.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <typeindex>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One registration.
struct Entry {
    /// What the method belongs to.
    Owner owner;
    /// Its name.
    std::string name;
    /// What it says about itself.
    MethodDoc doc;
    /// Whether the library registered it.
    bool built_in = false;
    /// The method, without its type.
    std::shared_ptr<const void> method;
};

/// The registries and the base classes, made on first use and never destroyed.
struct Globals {
    std::mutex mutex;
    std::vector<const RegistryBase *> registries;
    std::multimap<std::type_index, std::type_index> bases;
};

/// The one Globals.
Globals &aux_globals() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see the file's description
    static Globals &globals = *new Globals;
    return globals;
}

/// Whether a name is made of letters, digits, '_', '-' and '.' and starts with no digit; one of the
/// library may have a ':' ("exact:venum"), which in a backend sets off the device.
bool aux_valid_name(const std::string &name, bool built_in) {
    if (name.empty() || (name[0] >= '0' && name[0] <= '9')) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [built_in](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-' || c == '.' || (built_in && c == ':');
    });
}

/// The class and its base classes, the nearest first (breadth first, each once).
std::vector<std::type_index> aux_lineage(std::type_index type) {
    Globals &globals = aux_globals();
    const std::lock_guard<std::mutex> lock(globals.mutex);
    std::vector<std::type_index> lineage{type};
    for (std::size_t at = 0; at < lineage.size(); ++at) {
        const auto [first, last] = globals.bases.equal_range(lineage[at]);
        for (auto it = first; it != last; ++it) {
            if (std::find(lineage.begin(), lineage.end(), it->second) == lineage.end()) {
                lineage.push_back(it->second);
            }
        }
    }
    return lineage;
}

/// "'a', 'b', 'c'": the names quoted, separated by commas.
std::string aux_quoted(const std::vector<std::string> &names) {
    std::string out;
    for (const std::string &name : names) {
        out += (out.empty() ? "'" : ", '") + name + "'";
    }
    return out;
}

/// Raises Error::wrong_value for a name that is no name of a method.
void aux_check_name(const Owner &owner, const std::string &name, const std::string &noun,
                    bool built_in) {
    if (!aux_valid_name(name, built_in)) {
        CORA_FAIL(Error::wrong_value,
                  "'" + name + "' is no name of " + noun + " of " + owner.name() +
                      "; use letters, digits, '_', '-' and '.', not starting with a digit");
    }
}

/// Raises Error::wrong_value unless the entry may be replaced: a built-in one never, else only
/// with `replace`.
void aux_check_replace(const Entry &entry, bool built_in, bool replace, const std::string &noun) {
    const std::string what = "the " + noun + " '" + entry.name + "' of " + entry.owner.name();
    if (entry.built_in || built_in) {
        CORA_FAIL(Error::wrong_value, what + " is built in and cannot be replaced");
    }
    if (!replace) {
        CORA_FAIL(Error::wrong_value, what + " is taken; pass replace to replace it");
    }
}

/// The method of the name for the nearest class of the lineage that has one; null if none.
std::shared_ptr<const void> aux_nearest(const std::vector<Entry> &entries,
                                        const std::vector<std::type_index> &lineage,
                                        const std::string &operation, const std::string &name) {
    for (const std::type_index &type : lineage) {
        for (const Entry &e : entries) {
            if (e.owner == Owner{type, "", operation} && e.name == name) {
                return e.method;
            }
        }
    }
    return nullptr;
}

/// The entries of the classes of the lineage for the owner's operation, a name once.
std::vector<Choice> aux_entries(const std::vector<Entry> &entries,
                                const std::vector<std::type_index> &lineage, const Owner &owner,
                                const std::string &argument) {
    std::vector<Choice> out;
    std::set<std::string> seen;
    for (const std::type_index &type : lineage) {
        for (const Entry &e : entries) {
            if (e.owner == Owner{type, "", owner.operation} && seen.insert(e.name).second) {
                out.push_back({e.name, e.doc.description, e.doc.options,
                               e.built_in ? "built-in" : e.doc.source, false, e.built_in,
                               owner.name(), argument, e.doc.language, e.doc.call,
                               e.doc.guarantee});
            }
        }
    }
    return out;
}

/// The registries in the order they were made.
std::vector<const RegistryBase *> aux_made() {
    Globals &globals = aux_globals();
    const std::lock_guard<std::mutex> lock(globals.mutex);
    return globals.registries;
}

} // namespace

/// The entries of one registry and their lock.
struct RegistryBase::Table {
    std::mutex mutex;
    std::vector<Entry> entries;

    /// The position of the entry of exactly this owner and name; none if there is none. The
    /// mutex is held.
    std::ptrdiff_t at(const Owner &owner, const std::string &name) const {
        const auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry &e) {
            return e.owner == owner && e.name == name;
        });
        return it == entries.end() ? -1 : it - entries.begin();
    }
};


// ===========================================  MAIN  =========================================== //


// The owner ---------------------------------------------------------------------------------------

std::string Owner::name() const {
    // 1. "LinearSys.reach", or the function alone
    return class_name.empty() ? operation : class_name + "." + operation;
}


// The registry ------------------------------------------------------------------------------------

RegistryBase::RegistryBase(std::string argument, std::string noun, RegistryDoc doc)
    : argument_(std::move(argument)), noun_(std::move(noun)), doc_(std::move(doc)),
      // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see the description
      table_(new Table) {
    // 1. the registry lists itself, so that choices() finds it
    Globals &globals = aux_globals();
    const std::lock_guard<std::mutex> lock(globals.mutex);
    globals.registries.push_back(this);
}

std::shared_ptr<const void> RegistryBase::add_entry(const Owner &owner, const std::string &name,
                                                    std::shared_ptr<const void> method,
                                                    const MethodDoc &doc, bool replace,
                                                    bool built_in) {
    // 1. the name must be valid
    aux_check_name(owner, name, noun_, built_in);
    // 2. the table is locked while it changes
    const std::lock_guard<std::mutex> lock(table_->mutex);
    const std::ptrdiff_t at = table_->at(owner, name);
    // 3. a free name is added
    if (at < 0) {
        table_->entries.push_back({owner, name, doc, built_in, std::move(method)});
        return nullptr;
    }
    // 4. a taken name is replaced only on request, a built-in one never
    Entry &entry = table_->entries[static_cast<std::size_t>(at)];
    aux_check_replace(entry, built_in, replace, noun_);
    // 5. result: the method replaced
    entry.doc = doc;
    return std::exchange(entry.method, std::move(method));
}

std::shared_ptr<const void> RegistryBase::find_entry(const Owner &owner,
                                                     const std::string &name) const {
    // 1. the owner's class, then its base classes, the nearest first
    const std::vector<std::type_index> lineage = aux_lineage(owner.type);
    // 2. result: the entry of the nearest class that has one, the table locked while it is read
    const std::lock_guard<std::mutex> lock(table_->mutex);
    return aux_nearest(table_->entries, lineage, owner.operation, name);
}

std::vector<Owner> RegistryBase::owners() const {
    // 1. the table is locked while it is read
    const std::lock_guard<std::mutex> lock(table_->mutex);
    std::vector<Owner> out;
    // 2. each owner once, in the order of its first entry
    for (const Entry &e : table_->entries) {
        if (std::find(out.begin(), out.end(), e.owner) == out.end()) {
            out.push_back(e.owner);
        }
    }
    // 3. result
    return out;
}

std::vector<Choice> RegistryBase::list(const Owner &owner) const {
    // 1. the owner's class and its base classes
    const std::vector<std::type_index> lineage = aux_lineage(owner.type);
    // 2. the entries of each, a name once (the nearest class wins), the table locked while read
    const std::lock_guard<std::mutex> lock(table_->mutex);
    std::vector<Choice> out = aux_entries(table_->entries, lineage, owner, argument_);
    // 3. the default: the first built-in entry
    const auto first =
        std::find_if(out.begin(), out.end(), [](const Choice &c) { return c.built_in; });
    // 4. it is marked
    if (first != out.end()) {
        first->is_default = true;
    }
    // 5. result
    return out;
}

std::vector<std::string> RegistryBase::names(const Owner &owner) const {
    // 1. the names of the entries
    std::vector<std::string> out;
    // 2. each entry of the list
    for (const Choice &c : list(owner)) {
        out.push_back(c.name);
    }
    // 3. result
    return out;
}

std::string RegistryBase::unknown(const Owner &owner, const std::string &name) const {
    // 1. the names there are
    const std::vector<std::string> known = names(owner);
    // 2. result: the name, the closest one and all of them
    const std::string hint = did_you_mean(name, known);
    return "unknown " + noun_ + " '" + name + "' of " + owner.name() + hint +
           (known.empty() ? "; none is registered"
                          : (hint.empty() ? "; use " : " Use ") + aux_quoted(known));
}


// The list of registries and the base classes -----------------------------------------------------

std::vector<const RegistryBase *> registries() {
    // 1. all that were made
    std::vector<const RegistryBase *> out = aux_made();
    // 2. sorted by argument and first operation, since the order of creation depends on the program
    const auto key = [](const RegistryBase *r) {
        const std::vector<Owner> owners = r->owners();
        return std::pair(r->argument(), owners.empty() ? "" : owners.front().name());
    };
    std::sort(out.begin(), out.end(),
              [&](const RegistryBase *a, const RegistryBase *b) { return key(a) < key(b); });
    // 3. result
    return out;
}

std::pair<const void *, const void *> &given_slot() {
    // 1. one per thread
    static thread_local std::pair<const void *, const void *> given{};
    return given;
}

void declare_base(std::type_index derived, std::type_index base) {
    // 1. the list is locked while it changes
    Globals &globals = aux_globals();
    const std::lock_guard<std::mutex> lock(globals.mutex);
    // 2. a pair once
    const auto [first, last] = globals.bases.equal_range(derived);
    // 3. a new pair is added
    if (std::none_of(first, last, [&](const auto &p) { return p.second == base; })) {
        globals.bases.emplace(derived, base);
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
