// settings - the input checks: on or off per thread, and the guard of a public entry point
//
// MATLAB CORA's CHECKS_ENABLED, in three forms: the CMake option CORACPP_CHECKS (OFF compiles
// every check out), a process default (set_checks_enabled, or CORACPP_CHECKS=0 in the
// environment), and a scope that overrides it on one thread (ChecksScope). A public operation
// starts with `InputChecks checks; // ---` and its checks follow as one block, closed by
// `// end of input checks ---`: only the outermost operation on a thread checks, so operations
// that the library calls internally never validate again (CORA's and/and_ split). With the
// checks off nothing of the block runs but the guard: CORA_CHECK does not evaluate its condition.
//
// Syntax:
//           cora::ChecksScope off(false);   cora::set_checks_enabled(false);
//           InputChecks checks;   CORA_CHECK(cond, Error::wrong_value, [&] { return ...;
//           }); if (checks.on()) { ... }   checks.hand_over();
//
// See also: global/error.h, global/tensor/tensor.h (BackendScope), global/oracle/oracle.h

// Authors:       Tobias Ladner, Claude Opus 5.5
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
    explicit ChecksScope(bool enabled) noexcept;
    ~ChecksScope();
    ChecksScope(const ChecksScope &) = delete;
    ChecksScope &operator=(const ChecksScope &) = delete;

  private:
    signed char previous_;
};

namespace detail {

/// How many public entry points are active on this thread.
inline thread_local int entry_depth = 0;

} // namespace detail

/// The guard of a public entry point (the local `checks`): counts the depth, and on() says whether
/// this entry is the outermost one with checks on. For the library's own entry points only: a user
/// must not construct one, since it changes which call counts as the outermost (a user switches the
/// checks with ChecksScope). Empty with CORACPP_CHECKS=OFF; hand_over() ends the guard early.
class InputChecks {
  public:
    InputChecks() noexcept {
        if constexpr (detail::checks_compiled)
            active_ = ++detail::entry_depth == 1 && checks_enabled();
    }
    ~InputChecks() {
        if constexpr (detail::checks_compiled)
            if (!released_) --detail::entry_depth;
    }
    InputChecks(const InputChecks &) = delete;
    InputChecks &operator=(const InputChecks &) = delete;

    bool on() const noexcept { return detail::checks_compiled && active_; }

    /// Ends this entry before its function returns: the depth is back to what it was.
    void hand_over() noexcept {
        if constexpr (detail::checks_compiled) {
            if (released_) return;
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
    bool on() const noexcept { return detail::checks_compiled && checks_enabled(); }
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
