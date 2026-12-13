// error - the identifiers of cora::Error, its one raise, and the warning hook
//
// Syntax:
//           detail::raise(Error::wrong_value, "...", std::source_location::current());
//           warn("CORA:deprecated", "...");
//
// See also: cora/global/error.h, global/call_name.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's error and warning identifiers are raised through this hook.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "global/call_name.h"

#include <iostream>
#include <mutex>
#include <source_location>
#include <string>
#include <utility>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The identifier string and the C++ name of every Error::Id, in the order of the enum.
struct Names {
    const char *identifier, *name;
};
constexpr Names kNames[Error::count] = {
#define CORA_ERROR(name, identifier, meaning) {identifier, #name},
#include "cora/global/errors.def"
#undef CORA_ERROR
};

/// The handler of warnings and the lock that guards replacing it.
std::mutex &aux_warning_mutex() {
    static std::mutex mutex;
    return mutex;
}

WarningHandler &aux_warning_handler() {
    static WarningHandler handler = [](const std::string & /*identifier*/,
                                       const std::string &message) {
        std::cerr << "CORA warning: " << message << "\n";
    };
    return handler;
}

/// `message` with the function the user called in front, for a message raised at `where`.
std::string aux_named(const std::string &message, const std::source_location &where) {
    const std::string prefix = detail::call_prefix(where);
    return prefix.empty() ? message : prefix + ": " + message;
}

} // namespace


// ===========================================  MAIN  =========================================== //

const char *Error::identifier(Id id) noexcept { return kNames[id].identifier; }

const char *Error::name(Id id) noexcept { return kNames[id].name; }

namespace detail {

void raise(Error::Id id, const std::string &message, const std::source_location &where) {
    // 1. the error, with the names of the call in front
    throw Error(id, aux_named(message, where));
}

} // namespace detail

WarningHandler set_warning_handler(WarningHandler handler) {
    // 1. handlers are set one at a time
    std::lock_guard<std::mutex> lock(aux_warning_mutex());
    // 2. the handler so far
    WarningHandler previous = std::move(aux_warning_handler());
    // 3. the new handler
    aux_warning_handler() = std::move(handler);
    // 4. result
    return previous;
}

void warn(const std::string &identifier, const std::string &message,
          const std::source_location &where) {
    // 1. the handler
    WarningHandler handler;
    // 2. a copy of it, taken under the lock, so that it can be replaced meanwhile
    {
        std::lock_guard<std::mutex> lock(aux_warning_mutex());
        handler = aux_warning_handler();
    }
    // 3. the handler reports, if there is one
    if (handler) {
        handler(identifier, aux_named(message, where));
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
