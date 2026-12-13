// error - cora::Error with its identifiers, the check primitives and the warning hook
//
// Every error the library raises is a cora::Error: its identifier says what kind of mistake it
// is (the identifiers of errors.def, e.g. "CORA:dimensionMismatch"), its message what was wrong
// and how to fix it. what() is both, "CORA:dimensionMismatch: ...", as MATLAB shows an error, so
// that a program that prints what() of an exception shows where it came from; message() is the
// text alone, which Python shows under the name of the identifier's class. Input checks
// are helpers that raise through CORA_FAIL, which a public entry point calls once under
// `if (checks.on())` (see settings.h); an algorithm that fails on valid input uses CORA_FAIL too.
// Warnings go through one hook, which the Python package turns into warnings.warn.
//
// A message holds only its text: CORA_FAIL and warn put the function the user called in front, as
// Python writes it, from the guards of the public functions (settings.h) and from the place in the
// code. "Specification.inverse: the sets differ in dimension, 2 and 3"; an error from another
// public function inside it names that one as a hint, "LinearSys.reach (in Zonotope.plus): ...".
//
// Syntax:
//           if (!(Z.dim() == n)) CORA_FAIL(Error::dimension_mismatch, "...");
//           CORA_FAIL(Error::not_converged, "...");
//           CORA_FAIL_AT(Error::wrong_value, "...", where);
//           warn("CORA:solver", "...");
//           set_warning_handler([](const std::string &id, const std::string &message) {});
//
// See also: global/settings.h, global/within_tol.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/config.h"

#include <cstddef>
#include <functional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cora {
// Errors ------------------------------------------------------------------------------------------

/// An error of the library: an identifier of errors.def and a message.
class Error : public std::runtime_error {
  public:
    /// The identifiers of errors.def, in the order of that file.
    enum Id {
#define CORA_ERROR(name, identifier, meaning) name,
#include "cora/global/errors.def"
#undef CORA_ERROR
    };

    /// An error of the identifier id with a message; what() starts with the identifier.
    Error(Id id, const std::string &message)
        : std::runtime_error(std::string(identifier(id)) + ": " + message), id_(id),
          prefix_(std::string_view(identifier(id)).size() + 2) {}

    /// The identifier of the error.
    Id id() const noexcept { return id_; }

    /// The identifier string, e.g. "CORA:dimensionMismatch".
    const char *identifier() const noexcept { return identifier(id_); }

    /// The message without the identifier, as it was given.
    const char *message() const noexcept { return what() + prefix_; }

    /// The identifier string of `id`, e.g. "CORA:dimensionMismatch".
    static const char *identifier(Id id) noexcept;

    /// The C++ name of an identifier ("dimension_mismatch").
    static const char *name(Id id) noexcept;

    /// The number of identifiers.
    static constexpr int count = out_of_float_range + 1;

  private:
    Id id_;
    std::size_t prefix_; ///< the length of "identifier: " at the start of what()
};


// Warnings ----------------------------------------------------------------------------------------

/// What receives a warning: its identifier ("CORA:deprecated", ...) and the message, which starts
/// with the function the user called ("Zonotope.mink_diff: ...").
using WarningHandler =
    std::function<void(const std::string &identifier, const std::string &message)>;

/// Replaces the receiver of all warnings (default: one line on stderr, "CORA warning: <message>");
/// an empty one silences them. Returns the previous one.
WarningHandler set_warning_handler(WarningHandler handler);

/// Hands a warning to the handler, with the function the user called in front of the message
/// (`where` is the place of the call).
void warn(const std::string &identifier, const std::string &message,
          const std::source_location &where = std::source_location::current());


// Checks ------------------------------------------------------------------------------------------

namespace detail {

/// Throws Error(id, message) with the function the user called in front of the message (`where`
/// is the place of CORA_FAIL); the one place that raises a cora::Error.
[[noreturn]] void raise(Error::Id id, const std::string &message,
                        const std::source_location &where);

/// Whether the checks are compiled in (CMake option CORACPP_CHECKS).
inline constexpr bool checks_compiled = CORACPP_CHECKS != 0;

} // namespace detail
} // namespace cora

/// A failure that is not a wrong input (an algorithm that cannot go on, an option switch with no
/// branch left): always raised, checks or not. The message is the text alone; the function the
/// user called goes in front of it.
#define CORA_FAIL(id, message)                                                                     \
    ::cora::detail::raise((id), (message), std::source_location::current())

/// CORA_FAIL in the name of the function at `where`: for a helper that checks for a public function
/// without a guard of its own (a Tensor operation), which passes its place on as a default argument
/// `const std::source_location &where = std::source_location::current()`.
#define CORA_FAIL_AT(id, message, where) ::cora::detail::raise((id), (message), (where))

// ---------------------------------------  END OF CODE  ---------------------------------------- //
