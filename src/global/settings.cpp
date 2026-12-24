// settings - the default of the input checks, the scopes that override it, the calls of a thread
//
// Syntax:
//           set_checks_enabled(false);
//           ChecksScope off(false);
//           checks_enabled();
//           detail::calls().innermost;
//
// See also: cora/global/settings.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA switches its checks by options; here by scopes.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"

#include "cora/config.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The process default: false only if the environment says CORACPP_CHECKS=0 (or off, false).
bool aux_default_from_environment() {
    const char *value = std::getenv("CORACPP_CHECKS");
    if (!value) {
        return true;
    }
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
             std::strcmp(value, "OFF") == 0 || std::strcmp(value, "false") == 0);
}

std::atomic<bool> &aux_default() {
    static std::atomic<bool> enabled(aux_default_from_environment());
    return enabled;
}

/// This thread's override: -1 none, 0 off, 1 on.
thread_local signed char aux_override = -1;

} // namespace


// ===========================================  MAIN  =========================================== //

bool checks_enabled() noexcept {
    // 1. a scope's setting wins
    if (aux_override >= 0) {
        return aux_override == 1;
    }
    // 2. else the default
    return aux_default().load(std::memory_order_relaxed);
}

void set_checks_enabled(bool enabled) noexcept {
    // 1. the default setting
    aux_default().store(enabled, std::memory_order_relaxed);
}

ChecksScope::ChecksScope(bool enabled) noexcept : previous_(aux_override) {
    // 1. the setting of the scope, restored when it ends
    aux_override = enabled ? 1 : 0;
}

ChecksScope::~ChecksScope() { aux_override = previous_; }

namespace detail {

#if CORACPP_SHARED
Calls &calls() noexcept {
    // 1. the record of this thread, for every module of the process
    static constinit thread_local Calls thread_calls;
    return thread_calls;
}
#else
constinit thread_local Calls thread_calls;
#endif

} // namespace detail
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
