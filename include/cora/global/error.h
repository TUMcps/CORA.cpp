// error - cora::Error with its identifiers, the check primitives and the warning hook
//
// Every error the library raises is a cora::Error: its identifier says what kind of mistake it
// is (the identifiers of errors.def, e.g. "CORA:dimensionMismatch"), its message what was wrong
// and how to fix it. Input checks
// are helpers that raise through CORA_FAIL, which a public entry point calls once under
// `if (checks.on())` (see settings.h); an algorithm that fails on valid input uses CORA_FAIL too.
// Warnings go through one hook, which the Python package turns into warnings.warn.
//
// Syntax:
//           if (!(Z.dim() == n)) CORA_FAIL(Error::dimension_mismatch, "...");
//           CORA_FAIL(Error::not_converged, "...");
//           warn("CORA:solver", "...");
//
// See also: global/settings.h, global/within_tol.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   06-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/config.h"

#include <functional>
#include <stdexcept>
#include <string>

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

    /// An error of the identifier id with a message.
    Error(Id id, const std::string &message) : std::runtime_error(message), id_(id) {}

    /// The identifier of the error.
    Id id() const noexcept { return id_; }

    /// The identifier string, e.g. "CORA:dimensionMismatch".
    const char *identifier() const noexcept { return identifier(id_); }

    /// The identifier string of `id`, e.g. "CORA:dimensionMismatch".
    static const char *identifier(Id id) noexcept;

    /// The C++ name of an identifier ("dimension_mismatch").
    static const char *name(Id id) noexcept;

    /// The number of identifiers.
    static constexpr int count = report_to_dev + 1;

  private:
    Id id_;
};


// Warnings ----------------------------------------------------------------------------------------

/// What receives a warning: its identifier ("CORA:deprecated", ...) and the message.
using WarningHandler =
    std::function<void(const std::string &identifier, const std::string &message)>;

/// Replaces the receiver of all warnings (default: one line on stderr); an empty one silences
/// them. Returns the previous one.
WarningHandler set_warning_handler(WarningHandler handler);

/// Hands a warning to the handler.
void warn(const std::string &identifier, const std::string &message);


// Checks ------------------------------------------------------------------------------------------

namespace detail {

/// Throws Error(id, message); the one place that raises a cora::Error.
[[noreturn]] void raise(Error::Id id, const std::string &message);

/// Whether the checks are compiled in (CMake option CORACPP_CHECKS).
inline constexpr bool checks_compiled = CORACPP_CHECKS != 0;

} // namespace detail
} // namespace cora

/// A failure that is not a wrong input (an algorithm that cannot go on, an option switch with no
/// branch left): always raised, checks or not.
#define CORA_FAIL(id, message) ::cora::detail::raise((id), (message))

// ---------------------------------------  END OF CODE  ---------------------------------------- //
