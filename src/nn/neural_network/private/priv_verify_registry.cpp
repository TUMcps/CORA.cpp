// priv_verify_registry - the registries of verify's strategies by name, and its clock
//
// The registries map an option name to a strategy (attack, bounding, heuristic, input split
// heuristic); the built-ins are registered when a registry is first read, and a program's own
// registration (register_attack, ...) never replaces one. The clock of the deadlines is here too.
//
// See also: priv_verify_heuristics.cpp, priv_verify.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify has no registry
// CORA.cpp: coracpp/neuralNetwork/verify_registry

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The registries, filled with the built-ins on first use.
struct Registries {
    std::map<std::string, AttackFactory> attacks;
    std::map<std::string, BoundingFactory> boundings;
    std::map<std::string, Heuristic> heuristics;
    std::map<std::string, InputSplitHeuristic> input_splits;
    /// The names of the library, each after its kind: "attack pgd".
    std::set<std::string> built_in;
};


// The maps ----------------------------------------------------------------------------------------

std::mutex &aux_mutex() {
    static std::mutex m;
    return m;
}

/// The maps, and whether the built-ins are being registered (they never replace an entry).
Registries &aux_raw() {
    static Registries r;
    return r;
}
bool &aux_filling() {
    static bool filling = false;
    return filling;
}

/// The maps with the built-ins in them.
Registries &aux_registries() {
    static std::once_flag filled;
    std::call_once(filled, [] {
        aux_filling() = true;
        priv_register_heuristics();
        priv_register_attacks();
        priv_register_zonotack();
        priv_register_naive();
        aux_filling() = false;
    });
    return aux_raw();
}

/// Puts a strategy of a kind ("attack") into its map: a program's replaces an own one, never one
/// of the library.
template <class M, class V>
void aux_put(M &map, const std::string &kind, const std::string &name, V value) {
    const std::lock_guard<std::mutex> lock(aux_mutex());
    std::set<std::string> &built_in = aux_raw().built_in;
    const std::string key = kind + " " + name;
    if (aux_filling()) {
        built_in.insert(key);
    } else if (built_in.count(key) != 0) {
        CORA_FAIL(Error::wrong_value,
                  "the " + kind + " '" + name + "' is one of the library: choose another name");
    }
    map[name] = std::move(value);
}

/// The maps to register into: the built-ins first, unless they are being registered.
Registries &aux_target() { return aux_filling() ? aux_raw() : aux_registries(); }

/// The names of a map, sorted (a map is).
template <class M>
std::vector<std::string> aux_names(const M &map) {
    std::vector<std::string> names;
    names.reserve(map.size());
    for (const auto &[name, value] : map) {
        names.push_back(name);
    }
    return names;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The registries ----------------------------------------------------------------------------------

void register_attack(const std::string &name, AttackFactory factory) {
    // 1. the attack under its name
    aux_put(aux_target().attacks, "attack", name, std::move(factory));
}

void register_bounding(const std::string &name, BoundingFactory factory) {
    // 1. the bounding under its name
    aux_put(aux_target().boundings, "bounding", name, std::move(factory));
}

void register_heuristic(const std::string &name, Heuristic h) {
    // 1. the heuristic under its name
    aux_put(aux_target().heuristics, "heuristic", name, std::move(h));
}

void register_input_split_heuristic(const std::string &name, InputSplitHeuristic h) {
    // 1. the input split heuristic under its name
    aux_put(aux_target().input_splits, "input split heuristic", name, std::move(h));
}

// the names of each kind
std::vector<std::string> attack_names() { return aux_names(aux_registries().attacks); }
std::vector<std::string> bounding_names() { return aux_names(aux_registries().boundings); }
std::vector<std::string> heuristic_names() { return aux_names(aux_registries().heuristics); }
std::vector<std::string> input_split_heuristic_names() {
    // 1. the names of the input split heuristics
    return aux_names(aux_registries().input_splits);
}

std::unique_ptr<Attack> make_attack(const std::string &name, const NnVerifyOptions &options) {
    // 1. the registered attacks
    const Registries &r = aux_registries();
    // 2. the attack of the name
    const auto it = r.attacks.find(name);
    // 3. refused: no attack has that name
    if (it == r.attacks.end()) {
        CORA_FAIL(Error::wrong_field_value, "the attack '" + name + "' is unknown");
    }
    // 4. the attack of the options
    return it->second(options);
}

std::unique_ptr<Bounding> priv_make_bounding(const std::string &name,
                                             const NnVerifyOptions &options) {
    // 1. the registered boundings
    const Registries &r = aux_registries();
    // 2. the bounding of the name
    const auto it = r.boundings.find(name);
    // 3. refused: no bounding has that name
    if (it == r.boundings.end()) {
        CORA_FAIL(Error::wrong_field_value, "the bounding_method '" + name + "' is unknown");
    }
    // 4. the bounding of the options
    return it->second(options);
}

bool priv_is_own_bounding(const std::string &name) {
    // 1. registered by the program: not among the names of the library
    return aux_registries().built_in.count("bounding " + name) == 0;
}

const Heuristic &heuristic(const std::string &name) {
    // 1. the registered heuristics
    const Registries &r = aux_registries();
    // 2. the heuristic of the name
    const auto it = r.heuristics.find(name);
    // 3. refused: no heuristic has that name
    if (it == r.heuristics.end()) {
        CORA_FAIL(Error::wrong_field_value, "the heuristic '" + name + "' is unknown");
    }
    // 4. the heuristic
    return it->second;
}

const InputSplitHeuristic &priv_input_split_heuristic(const std::string &name) {
    // 1. the registered input split heuristics
    const Registries &r = aux_registries();
    // 2. the input split heuristic of the name
    const auto it = r.input_splits.find(name);
    // 3. refused: no input split heuristic has that name
    if (it == r.input_splits.end()) {
        CORA_FAIL(Error::wrong_field_value, "the input_split_heuristic '" + name + "' is unknown");
    }
    // 4. the input split heuristic
    return it->second;
}

double now_seconds() {
    // 1. the clock that never goes back
    using clock = std::chrono::steady_clock;
    // 2. its time since its epoch, in seconds
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void check_deadline(double deadline) {
    // 1. refused once the deadline has passed
    if (now_seconds() >= deadline) {
        CORA_FAIL(Error::deadline, "the deadline of the verification passed");
    }
}

bool is_deadline(const std::exception &error) {
    // 1. the error is a library error
    const auto *e = dynamic_cast<const Error *>(&error);
    // 2. of the identifier that check_deadline raises
    return e && e->id() == Error::deadline;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
