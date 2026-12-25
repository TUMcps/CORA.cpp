// settings - the input checks: on or off per thread, and the guard of a public entry point
//
// The checks of inputs, as MATLAB's CHECKS_ENABLED, in three forms: the CMake option CORACPP_CHECKS
// (OFF compiles every check out), a process default (set_checks_enabled, or CORACPP_CHECKS=0 in the
// environment), and a scope that overrides it on one thread (ChecksScope). A public operation
// starts with `// check inputs`, `InputChecks checks;` and the call of its check helper,
// `if (checks.on()) aux_check_inputs(...);`: only the outermost operation on a thread checks, so
// operations that the library calls internally never validate again. With the checks off no
// condition is evaluated: the helper is not called. The guards also remember, on each thread, which
// public functions are active: an error or a warning names the one the user called (error.h).
//
// Syntax:
//           cora::ChecksScope off(false);
//           cora::set_checks_enabled(false);
//           InputChecks checks;
//           if (checks.on()) aux_check_inputs(...);
//           checks.hand_over();
//           detail::NamedCall call("LinearSys.reach");
//
// See also: global/error.h, global/tensor/tensor.h (BackendScope), global/oracle/oracle.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"

#include <source_location>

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


// The calls of a thread ---------------------------------------------------------------------------

namespace detail {

/// A public function active on this thread: where its guard stands (or the name a binding gives
/// it), and the active call it was made from.
struct Call {
    std::source_location where; ///< the place of the guard, in the function
    const char *name;           ///< a name given by hand, or nullptr for the one of `where`
    const Call *caller;         ///< the call this one was made from, or nullptr
};

/// The public functions active on this thread.
struct Calls {
    int entry_depth = 0;             ///< how many of them check, or would check, their inputs
    const Call *innermost = nullptr; ///< the one entered last
};

/// The calls of this thread; a worker thread starts with none. The library defines them once: an
/// inline variable would be a second record in a module with hidden symbols (the Python module).
#if CORACPP_SHARED
/// The calls of this thread.
Calls &calls() noexcept;
#else
// two forms: a DLL cannot export a thread_local, and in one module the call costs time for nothing
extern constinit thread_local Calls thread_calls;
/// The calls of this thread; a worker thread starts with none.
inline Calls &calls() noexcept { return thread_calls; }
#endif

/// Names the call of a Python binding that has no C++ function of the same name, for the messages
/// raised while it runs ("LinearSys.reach"); `name` must outlive the scope. Library-internal.
class NamedCall {
  public:
    /// Enters the call `name`.
    explicit NamedCall(const char *name) noexcept
        : calls_(calls()), call_{{}, name, calls_.innermost} {
        calls_.innermost = &call_;
    }

    /// Leaves it.
    ~NamedCall() { calls_.innermost = call_.caller; }

    /// A call cannot be copied.
    NamedCall(const NamedCall &) = delete;

    /// A call cannot be assigned.
    NamedCall &operator=(const NamedCall &) = delete;

  private:
    Calls &calls_; // of the thread that entered, looked up once
    Call call_;
};

} // namespace detail


// The guards --------------------------------------------------------------------------------------

/// The guard of a public entry point (the local `checks`): on() says whether it is the outermost
/// one with checks on; it records its function for the messages. Library-internal: a user switches
/// the checks with ChecksScope.
class InputChecks {
  public:
    /// Enters a public function (`where` is the place of `checks` in it), with the checks of the
    /// current setting.
    explicit InputChecks(std::source_location where = std::source_location::current()) noexcept
        : calls_(detail::calls()), call_{where, nullptr, calls_.innermost} {
        calls_.innermost = &call_;
        if constexpr (detail::checks_compiled) {
            active_ = ++calls_.entry_depth == 1 && checks_enabled();
        }
    }

    /// Leaves the public function.
    ~InputChecks() {
        calls_.innermost = call_.caller;
        if constexpr (detail::checks_compiled) {
            if (!released_) {
                --calls_.entry_depth;
            }
        }
    }

    /// The guard cannot be copied.
    InputChecks(const InputChecks &) = delete;

    /// The guard cannot be assigned.
    InputChecks &operator=(const InputChecks &) = delete;

    /// Whether this entry checks its inputs.
    bool on() const noexcept { return detail::checks_compiled && active_; }

    /// From here on, the functions called next check their own inputs, as if the user had called
    /// them: for a function that passes its arguments on to the same operation of another class.
    /// The messages still name this function first.
    void hand_over() noexcept {
        if constexpr (detail::checks_compiled) {
            if (released_) {
                return;
            }
            --calls_.entry_depth;
            released_ = true;
            active_ = false;
        }
    }

  private:
    detail::Calls &calls_; // of the thread that entered, looked up once
    detail::Call call_;
    bool active_ = false;
    [[maybe_unused]] bool released_ = false;
};

/// The guard of a validate...(): checks whenever the checks are on, at any depth, since the entry
/// point that calls it does so only when it checks itself; it records its function too.
class Validation {
  public:
    /// Enters a check (`where` is the place of `checks` in it), for the messages.
    explicit Validation(std::source_location where = std::source_location::current()) noexcept
        : calls_(detail::calls()), call_{where, nullptr, calls_.innermost} {
        calls_.innermost = &call_;
    }

    /// Leaves it.
    ~Validation() { calls_.innermost = call_.caller; }

    /// A guard cannot be copied.
    Validation(const Validation &) = delete;

    /// A guard cannot be assigned.
    Validation &operator=(const Validation &) = delete;

    /// Whether the inputs are checked now.
    bool on() const noexcept { return detail::checks_compiled && checks_enabled(); }

  private:
    detail::Calls &calls_; // of the thread that entered, looked up once
    detail::Call call_;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
