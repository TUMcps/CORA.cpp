// verbose - the switches of verbose output, their lookup, and the infos and results
//
// The settings are two sets of the same tiers, one of set_verbose and one of CORA_VERBOSE (read
// once); a lookup goes through the tiers of set_verbose, then of the environment, the most
// specific first, under one lock: one lookup per output, never per step.
//
// Syntax:
//           set_verbose("LinearSys.reach", Output::progress, false);
//           bool shown = verbose(Output::info, "LinearSys.reach");
//           print_info("example", "example_linear.cpp");
//
// See also: cora/global/verbose.h, cora/global/terminal.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA switches its output with the option `verbose` of each function.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/verbose.h"
#include "cora/global/message.h"
#include "cora/global/terminal.h"
#include "global/call_name.h"

#include <array>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of kinds of verbose output.
constexpr int kKinds = 5;

/// The switches of one function, or of everything: all its output, and each kind.
struct Switches {
    std::optional<bool> all;
    std::array<std::optional<bool>, kKinds> kinds;
};

/// One set of settings: everything, and per function.
struct Settings {
    Switches global;
    std::map<std::string, Switches, std::less<>> functions;
};

/// The kind of a name, -1 for none.
int aux_kind(const std::string &name) {
    for (int k = 0; k < kKinds; ++k) {
        if (name == output_name(Output(k))) {
            return k;
        }
    }
    return -1;
}

/// "0", "false", "off" as false, anything else as true.
bool aux_on(const std::string &value) {
    return value != "0" && value != "false" && value != "off" && value != "no";
}

/// The switch of a function (or of everything for ""), and of a kind (-1: all of it).
std::optional<bool> &aux_switch(Settings &s, const std::string &function, int kind) {
    Switches &w = function.empty() ? s.global : s.functions[function];
    return kind < 0 ? w.all : w.kinds[static_cast<std::size_t>(kind)];
}

/// The settings of CORA_VERBOSE: "0", or "key=value,..." with a key a kind, a function, or
/// "function:kind".
Settings aux_environment() {
    Settings s;
    const char *raw = std::getenv("CORA_VERBOSE"); // NOLINT(concurrency-mt-unsafe): read once
    std::stringstream in(raw == nullptr ? "" : raw);
    for (std::string item; std::getline(in, item, ',');) {
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) {
            s.global.all = aux_on(item);
            continue;
        }
        const std::string key = item.substr(0, eq), value = item.substr(eq + 1);
        const std::size_t colon = key.find(':');
        if (colon != std::string::npos) {
            aux_switch(s, key.substr(0, colon), aux_kind(key.substr(colon + 1))) = aux_on(value);
        } else if (aux_kind(key) >= 0) {
            aux_switch(s, "", aux_kind(key)) = aux_on(value);
        } else {
            aux_switch(s, key, -1) = aux_on(value);
        }
    }
    return s;
}

/// The lock of the settings, the settings of set_verbose, and those of the environment.
std::mutex &aux_mutex() {
    static std::mutex mutex;
    return mutex;
}

Settings &aux_settings() {
    static Settings settings;
    return settings;
}

const Settings &aux_env_settings() {
    static const Settings settings = aux_environment();
    return settings;
}

/// The most specific switch of one set of settings, if any is set.
std::optional<bool> aux_lookup(const Settings &s, int kind, const std::string &function) {
    const auto it = function.empty() ? s.functions.end() : s.functions.find(function);
    if (it != s.functions.end() && it->second.kinds[static_cast<std::size_t>(kind)]) {
        return it->second.kinds[static_cast<std::size_t>(kind)];
    }
    if (it != s.functions.end() && it->second.all) {
        return it->second.all;
    }
    if (s.global.kinds[static_cast<std::size_t>(kind)]) {
        return s.global.kinds[static_cast<std::size_t>(kind)];
    }
    return s.global.all;
}

/// Sets one switch and returns what it was.
std::optional<bool> aux_set(const std::string &function, int kind, std::optional<bool> on) {
    const std::lock_guard<std::mutex> lock(aux_mutex());
    return std::exchange(aux_switch(aux_settings(), function, kind), on);
}

/// The handler of infos and results and the lock that guards replacing it.
std::mutex &aux_handler_mutex() {
    static std::mutex mutex;
    return mutex;
}

InfoHandler &aux_handler() {
    static InfoHandler handler = [](const Message &message, Output /*kind*/) {
        terminal::write(terminal::Stream::out, terminal::format(message, terminal::Stream::out));
    };
    return handler;
}

/// Hands a message of the active call to the handler, if its kind is shown.
void aux_emit(MessageKind kind, const std::string &id, const std::string &text,
              std::optional<bool> call, Output output, std::optional<double> time_s) {
    const detail::CallNames names = detail::active_call_names();
    if (!verbose(output, names.call, call)) {
        return;
    }
    InfoHandler handler;
    {
        const std::lock_guard<std::mutex> lock(aux_handler_mutex());
        handler = aux_handler();
    }
    if (handler) {
        handler(Message{kind, id, names.call, names.inner_call, text, {}, time_s}, output);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The names ---------------------------------------------------------------------------------------

const char *output_name(Output kind) noexcept {
    // 1. result: the name of the kind
    static constexpr std::array<const char *, kKinds> names = {"info", "table", "progress",
                                                               "result", "banner"};
    return names[static_cast<std::size_t>(kind)];
}

const char *verdict_name(ResultVerdict verdict) noexcept {
    // 1. result: the name of the verdict
    static constexpr std::array<const char *, 3> names = {"verified", "falsified", "unknown"};
    return names[static_cast<std::size_t>(verdict)];
}


// The switches ------------------------------------------------------------------------------------

void set_verbose(bool on) {
    // 1. the switch of everything
    aux_set("", -1, on);
}

void set_verbose(Output kind, bool on) {
    // 1. the switch of the kind
    aux_set("", static_cast<int>(kind), on);
}

void set_verbose(const std::string &function, bool on) {
    // 1. the switch of the function
    aux_set(function, -1, on);
}

void set_verbose(const std::string &function, Output kind, bool on) {
    // 1. the switch of the kind of the function
    aux_set(function, static_cast<int>(kind), on);
}

void reset_verbose() {
    // 1. no setting of set_verbose left
    const std::lock_guard<std::mutex> lock(aux_mutex());
    aux_settings() = Settings{};
}

bool verbose(Output kind, const std::string &function, std::optional<bool> call) {
    // 1. the call's own setting
    if (call) {
        return *call;
    }
    // 2. the most specific one of set_verbose, then of the environment
    const int k = static_cast<int>(kind);
    const std::lock_guard<std::mutex> lock(aux_mutex());
    const std::optional<bool> set = aux_lookup(aux_settings(), k, function);
    // 3. result: on without any setting
    return set.value_or(aux_lookup(aux_env_settings(), k, function).value_or(true));
}

bool verbose_names_functions() {
    // 1. the settings of set_verbose and of the environment
    const std::lock_guard<std::mutex> lock(aux_mutex());
    // 2. result: one of them has a function
    return !aux_settings().functions.empty() || !aux_env_settings().functions.empty();
}

VerboseScope::VerboseScope(bool on) : kind_(-1), previous_(aux_set("", -1, on)) {
    // the switch of everything, until the scope ends
}

VerboseScope::VerboseScope(Output kind, bool on)
    : kind_(static_cast<int>(kind)), previous_(aux_set("", kind_, on)) {
    // the switch of the kind, until the scope ends
}

VerboseScope::VerboseScope(const std::string &function, bool on)
    : function_(function), kind_(-1), previous_(aux_set(function, -1, on)) {
    // the switch of the function, until the scope ends
}

VerboseScope::VerboseScope(const std::string &function, Output kind, bool on)
    : function_(function), kind_(static_cast<int>(kind)), previous_(aux_set(function, kind_, on)) {
    // the switch of the kind of the function, until the scope ends
}

VerboseScope::~VerboseScope() {
    // 1. the switch as it was before
    aux_set(function_, kind_, previous_);
}


// The infos and results ---------------------------------------------------------------------------

InfoHandler set_info_handler(InfoHandler handler) {
    // 1. the handler so far, replaced under the lock
    const std::lock_guard<std::mutex> lock(aux_handler_mutex());
    InfoHandler previous = std::move(aux_handler());
    aux_handler() = std::move(handler);
    // 2. result
    return previous;
}

void print_info(const std::string &topic, const std::string &text, std::optional<bool> call,
                Output kind, std::optional<double> time_s) {
    // 1. the info, to the handler, if its kind is shown
    aux_emit(MessageKind::info, topic, text, call, kind, time_s);
}

void print_result(ResultVerdict verdict, const std::string &text, std::optional<bool> call,
                  std::optional<double> time_s) {
    // 1. the result, to the handler, if results are shown
    aux_emit(MessageKind::result, verdict_name(verdict), text, call, Output::result, time_s);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
