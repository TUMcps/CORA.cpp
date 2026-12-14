// error - cora::Error with its identifiers, the check primitives and the warning hook
//
// Every error the library raises is a cora::Error: its identifier says what kind of mistake it
// is (the identifiers of errors.def, e.g. "CORA:dimensionMismatch"), its message what was wrong
// and how to fix it. Behind both stands the record (message.h): the id, the call, the text and the
// arguments of help. what() is the block a terminal shows without colour, "CORA error
// (dimensionMismatch):" and the text under it, so that a program that prints what() shows where
// the error came from; message() is the text alone on one line, which Python shows under the name
// of the identifier's class. Input checks are helpers that raise through CORA_FAIL, which a public
// entry point calls once under `if (checks.on())` (see settings.h). Warnings have kinds of their
// own (warnings.def) and go through one hook, which the Python package turns into warnings.warn.
// CORA_FAIL and warn put the function the user called in front, from the guards of settings.h.
//
// Syntax:
//           if (!(Z.dim() == n)) CORA_FAIL(Error::dimension_mismatch, "...");
//           CORA_FAIL(Error::not_converged, "...");
//           CORA_FAIL_AT(Error::wrong_value, "...", where);
//           CORA_FAIL_HELP(Error::wrong_value, "...", topic);
//           warn(Warning::approximation, "...");
//           set_warning_handler([](const Message &warning) {});
//           const Message &record = e.record();
//
// See also: global/message.h, global/terminal.h, global/settings.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/config.h"
#include "cora/global/message.h"

#include <functional>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace cora {
// Errors ------------------------------------------------------------------------------------------

/// An error of the library: an identifier of errors.def, a message, and the record behind both.
class Error : public std::runtime_error {
  public:
    /// The identifiers of errors.def, in the order of that file.
    enum Id {
#define CORA_ERROR(name, identifier, meaning) name,
#include "cora/global/errors.def"
#undef CORA_ERROR
    };

    /// An error of the identifier id with a message that names no call.
    Error(Id id, const std::string &message);

    /// An error of the identifier id with its record (the kind and the id are set from `id`) and
    /// the place of the user's call, "sets/cont_set/plus.cpp:41" ("" if unknown).
    Error(Id id, Message record, const std::string &place = "");

    /// The identifier of the error.
    Id id() const noexcept { return id_; }

    /// The identifier string, e.g. "CORA:dimensionMismatch".
    const char *identifier() const noexcept { return identifier(id_); }

    /// The message on one line, the call in front of the text, without the identifier.
    const char *message() const noexcept { return line_->c_str(); }

    /// The record: kind, id, call, inner call, text and help.
    const Message &record() const noexcept { return *record_; }

    /// The place of the guard of the user's call in the library, "sets/cont_set/plus.cpp:41"; ""
    /// if it is unknown.
    const std::string &place() const noexcept { return *place_; }

    /// The return addresses of the stack where the error was raised, innermost first (empty on a
    /// platform without a way to capture them); the terminate handler turns them into the user's
    /// frames.
    const std::vector<void *> &frames() const noexcept { return *frames_; }

    /// The identifier string of `id`, e.g. "CORA:dimensionMismatch".
    static const char *identifier(Id id) noexcept;

    /// The C++ name of an identifier ("dimension_mismatch").
    static const char *name(Id id) noexcept;

    /// What the identifier means, the description column of errors.def.
    static const char *meaning(Id id) noexcept;

    /// The number of identifiers.
    static constexpr int count = out_of_float_range + 1;

  private:
    Id id_;
    std::shared_ptr<const Message> record_; ///< shared, so that copying the error cannot throw
    std::shared_ptr<const std::string> line_;
    std::shared_ptr<const std::string> place_;
    std::shared_ptr<const std::vector<void *>> frames_;
};


// Warnings ----------------------------------------------------------------------------------------

/// The kinds of warnings: the rows of warnings.def.
class Warning {
  public:
    /// The kinds of warnings, in the order of warnings.def.
    enum Id {
#define CORA_WARNING(name, identifier, meaning) name,
#include "cora/global/warnings.def"
#undef CORA_WARNING
    };

    /// The identifier string, e.g. "CORA:approximation".
    static const char *identifier(Id id) noexcept;

    /// The C++ name of a kind ("ignored_input").
    static const char *name(Id id) noexcept;

    /// What the kind means, the description column of warnings.def.
    static const char *meaning(Id id) noexcept;

    /// The number of kinds.
    static constexpr int count = deprecated + 1;
};

/// What receives a warning: its record, whose text the call stands in front of (line()).
using WarningHandler = std::function<void(const Message &warning)>;

/// Replaces the receiver of all warnings (default: the block "CORA warning (<id>):" on stderr, or
/// a JSON line with set_output(OutputFormat::json)); an empty one silences them. Returns the
/// previous one.
WarningHandler set_warning_handler(WarningHandler handler);

/// Hands a warning of the kind `id` to the handler, with the function the user called (`where` is
/// the place of the call).
void warn(Warning::Id id, const std::string &message,
          const std::source_location &where = std::source_location::current());


// Checks ------------------------------------------------------------------------------------------

namespace detail {

/// Throws Error(id, message) with the function the user called in its record (`where` is the place
/// of CORA_FAIL); the one place that raises a cora::Error.
[[noreturn]] void raise(Error::Id id, const std::string &message, const std::source_location &where,
                        const std::vector<std::string> &topic = {});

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

/// CORA_FAIL whose help line points into a table of the call's help: `topic` is the argument and
/// the entry, as std::vector<std::string>{"alg", "standard"}.
#define CORA_FAIL_HELP(id, message, topic)                                                         \
    ::cora::detail::raise((id), (message), std::source_location::current(), (topic))

// ---------------------------------------  END OF CODE  ---------------------------------------- //
