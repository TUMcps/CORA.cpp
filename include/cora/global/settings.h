// settings - the input checks: on or off per thread, and the guard of a public entry point
//
// The checks of inputs, as MATLAB's CHECKS_ENABLED, in three forms: the CMake option CORACPP_CHECKS
// (OFF compiles every check out), a process default (set_checks_enabled, or CORACPP_CHECKS=0 in the
// environment), and a scope that overrides it on one thread (ChecksScope). A public operation
// starts with `// check inputs`, `InputChecks checks;` and the call of its check helper,
// `if (checks.on()) aux_check_inputs(...);`: only the outermost operation on a thread checks, so
// operations that the library calls internally never validate again. With the checks off no
// condition is evaluated: the helper is not called.
//
// Syntax:
//           cora::ChecksScope off(false);
//           cora::set_checks_enabled(false);
//           InputChecks checks;
//           if (checks.on()) aux_check_inputs(...);
//           checks.hand_over();
//
// See also: global/error.h, global/tensor/tensor.h (BackendScope), global/oracle/oracle.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   06-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"

namespace cora {

/// Whether this thread checks inputs: its innermost ChecksScope, else the process default.
bool checks_enabled() noexcept;

/// The process default of the checks, for threads without a ChecksScope (initially true, or
/// false if the environment has CORACPP_CHECKS=0).
void set_checks_enabled(bool enabled) noexcept;

/// Turns the checks on or off on this thread until the scope ends.
class ChecksScope {
  public:
    /// Turns the input checks on or off for the scope.
    explicit ChecksScope(bool enabled) noexcept;

    /// Restores the checks that were set before.
    ~ChecksScope();

    /// A scope cannot be copied.
    ChecksScope(const ChecksScope &) = delete;

    /// A scope cannot be assigned.
    ChecksScope &operator=(const ChecksScope &) = delete;

  private:
    signed char previous_;
};

namespace detail {

/// How many public entry points are active on this thread.
inline thread_local int entry_depth = 0;

} // namespace detail

/// The guard of a public entry point (the local `checks`): on() says whether this entry is the
/// outermost one with checks on. Library-internal: a user switches the checks with ChecksScope, as
/// a guard of their own changes which call is outermost. Empty with CORACPP_CHECKS=OFF.
class InputChecks {
  public:
    /// Enters a public function, with the checks of the current setting.
    InputChecks() noexcept {
        if constexpr (detail::checks_compiled) {
            active_ = ++detail::entry_depth == 1 && checks_enabled();
        }
    }

    /// Leaves the public function.
    ~InputChecks() {
        if constexpr (detail::checks_compiled) {
            if (!released_) {
                --detail::entry_depth;
            }
        }
    }

    /// The guard cannot be copied.
    InputChecks(const InputChecks &) = delete;

    /// The guard cannot be assigned.
    InputChecks &operator=(const InputChecks &) = delete;

    /// Whether this entry checks its inputs.
    bool on() const noexcept { return detail::checks_compiled && active_; }

    /// Ends this entry before its function returns: the depth is back to what it was.
    void hand_over() noexcept {
        if constexpr (detail::checks_compiled) {
            if (released_) {
                return;
            }
            --detail::entry_depth;
            released_ = true;
            active_ = false;
        }
    }

  private:
    bool active_ = false;
    [[maybe_unused]] bool released_ = false;
};

/// The guard of a validate() of an option struct: checks whenever the checks are on, at any
/// depth, since the entry point that calls it does so only when it checks itself.
class Validation {
  public:
    /// Whether the inputs are checked now.
    bool on() const noexcept { return detail::checks_compiled && checks_enabled(); }
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
