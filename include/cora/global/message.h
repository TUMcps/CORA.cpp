// message - the record behind every message CORA++ shows: kind, id, call, text and help
//
// An error, a warning, an info or a result is first a record, then one of its renderings: the
// coloured block of a terminal (terminal.h), the plain block of what(), the one line of message()
// and str(e), or one JSON object for programs (set_output). The record holds the facts once: the
// kind, the id of its table (errors.def, warnings.def, the topic of an info or the verdict of a
// result), the function the user called and the public function inside it that raised, the text,
// and the arguments of help that explain it. The descriptions of the ids are the meaning columns of
// errors.def and warnings.def, never a second text.
//
// Syntax:
//           Message m{MessageKind::warning, "approximation", "Zonotope.mink_diff", "", "..."};
//           std::string line = m.line();
//           std::string json = m.json();
//           std::string kind = kind_name(MessageKind::error);
//
// Outputs:
//           line - "call (in inner_call): text", what message() and str(e) show
//           json - the record as one JSON object, on one line
//           kind - "error", "warning", "info" or "result"
//
// See also: cora/global/error.h, cora/global/terminal.h, cora/global/verbose.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA prints its messages as text only.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cora {

/// The language whose call forms, type names and literals a text uses.
enum class Language {
    /// C++: sys.reach(problem, alg::Standard{...}), double, true.
    cpp,
    /// Python: sys.reach(X0, alg="standard"), float, True.
    python,
};

/// What a message is: an error, a warning, an info of a verbose run, or the verdict of a check.
enum class MessageKind {
    /// A cora::Error: "CORA error (<id>):".
    error,
    /// A warning of warnings.def: "CORA warning (<id>):".
    warning,
    /// An info of a verbose run: "CORA info (<topic>):".
    info,
    /// The verdict of a check: "CORA result (<verdict>):".
    result,
};

/// The record of a message.
struct Message {
    /// What it is.
    MessageKind kind = MessageKind::info;
    /// The id in its table ("dimensionMismatch", "approximation"), an info's topic ("example"),
    /// a result's verdict ("verified").
    std::string id;
    /// The function the user called, "LinearSys.reach"; "" if none has a name.
    std::string call;
    /// The public function inside it that raised, "Zonotope.plus"; "" if it is the call itself.
    std::string inner_call;
    /// The text, without the names in front; a line break starts a new line of the block.
    std::string text;
    /// The arguments of help that explain it, {"LinearSys.reach", "alg", "standard"}; empty if
    /// help has no page of the call (Python: None).
    std::vector<std::string> help;
    /// The duration the text states, in seconds (JSON: "time_s"); none if it states none.
    std::optional<double> time_s = std::nullopt;

    /// The names in front of the text: "LinearSys.reach (in Zonotope.plus)", "" if none.
    std::string names() const;

    /// The text with the names in front, on one line: what message() and str(e) show.
    std::string line() const;

    /// The record as one JSON object on one line, with the description of its id.
    std::string json() const;
};

/// "error", "warning", "info" or "result".
const char *kind_name(MessageKind kind) noexcept;

/// The description of an error's or a warning's id (the meaning column of its table); "" for
/// another kind or an unknown id.
std::string id_description(MessageKind kind, std::string_view id);

/// `text` as a JSON string, with the quotes.
std::string json_string(std::string_view text);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
