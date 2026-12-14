// verbose - the switches of verbose output, and the infos and results it prints
//
// Infos, tables, progress lines, results and the banner of the examples are verbose output; every
// one can be switched off, down to one kind of one function. The function is the call name of
// the messages ("LinearSys.reach"), so no function needs a switch of its own. The most specific
// setting wins: the call's own (the `verbose` of its options) > function and kind > function >
// kind > everything > the environment, CORA_VERBOSE=0 or CORA_VERBOSE=progress=0,LinearSys.reach=0
// (a function and a kind: LinearSys.reach:progress=0). Without any setting it is on. Errors are
// not verbose output; warnings have their own handler (error.h). An info or a result goes to one
// handler: by default its block on stdout (terminal.h), in Python the logging logger of its call.
//
// Syntax:
//           set_verbose(on);
//           set_verbose(kind, on);
//           set_verbose(function, on);
//           set_verbose(function, kind, on);
//           VerboseScope quiet(false);
//           VerboseScope quiet(function, kind, false);
//           reset_verbose();
//           bool shown = verbose(kind, function);
//           bool shown = verbose(kind, function, call);
//           print_info(topic, text);
//           print_info(topic, text, call, kind);
//           print_result(verdict, text);
//           print_result(verdict, text, call);
//           InfoHandler previous = set_info_handler(handler);
//
// Inputs:
//           on - whether the output is shown
//           kind - Output::info, Output::table, Output::progress, Output::result, Output::banner
//           function - a call name, "LinearSys.reach"
//           call - the setting of the call itself; optional, default: none
//           topic - the id of the info, "example"
//           text - the message
//           verdict - ResultVerdict::verified, ResultVerdict::falsified or ResultVerdict::unknown
//           handler - what receives an info or a result, and its kind
//
// Outputs:
//           shown - whether the output of that kind and function is shown
//           previous - the handler before
//
// See also: cora/global/terminal.h, cora/global/message.h, cora/global/error.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA switches its output with the option `verbose` of each function.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/message.h"

#include <functional>
#include <optional>
#include <string>

namespace cora {

/// The kinds of verbose output.
enum class Output {
    /// A "CORA info (<topic>):" block.
    info,
    /// A CORA table (table.h), its header, rows and summary.
    table,
    /// A progress line.
    progress,
    /// A "CORA result (<verdict>):" block.
    result,
    /// The blocks that open and close an example.
    banner,
};

/// The verdicts of a check.
enum class ResultVerdict {
    /// The property holds (shown in the colour of safe sets).
    verified,
    /// The property is violated (the colour of unsafe sets).
    falsified,
    /// Neither could be shown.
    unknown,
};

/// "info", "table", "progress", "result" or "banner".
const char *output_name(Output kind) noexcept;

/// "verified", "falsified" or "unknown".
const char *verdict_name(ResultVerdict verdict) noexcept;

/// Switches all verbose output on or off.
void set_verbose(bool on);

/// Switches one kind of verbose output on or off.
void set_verbose(Output kind, bool on);

/// Switches the verbose output of one function on or off ("LinearSys.reach").
void set_verbose(const std::string &function, bool on);

/// Switches one kind of verbose output of one function on or off.
void set_verbose(const std::string &function, Output kind, bool on);

/// Forgets every setting of set_verbose; the environment's CORA_VERBOSE stays.
void reset_verbose();

/// Whether the output of `kind` of `function` is shown, with the call's own setting `call`.
bool verbose(Output kind, const std::string &function = "", std::optional<bool> call = {});

/// Whether a setting of set_verbose or CORA_VERBOSE names a function (else the function does not
/// matter, and its name need not be looked up).
bool verbose_names_functions();

/// Sets one switch of set_verbose until the scope ends, then restores it.
class VerboseScope {
  public:
    /// All verbose output, for the scope.
    explicit VerboseScope(bool on);

    /// One kind, for the scope.
    VerboseScope(Output kind, bool on);

    /// One function, for the scope.
    VerboseScope(const std::string &function, bool on);

    /// One kind of one function, for the scope.
    VerboseScope(const std::string &function, Output kind, bool on);

    /// Restores the setting before the scope.
    ~VerboseScope();

    /// A scope cannot be copied.
    VerboseScope(const VerboseScope &) = delete;

    /// A scope cannot be assigned.
    VerboseScope &operator=(const VerboseScope &) = delete;

  private:
    std::string function_;
    int kind_;                     ///< the kind, or -1 for all
    std::optional<bool> previous_; ///< the setting before the scope
};

/// What receives an info or a result, and the kind of verbose output it is.
using InfoHandler = std::function<void(const Message &message, Output kind)>;

/// Replaces the receiver of infos and results (default: the block on stdout, or a JSON line with
/// OutputFormat::json); an empty one silences them. Returns the previous one.
InfoHandler set_info_handler(InfoHandler handler);

/// Prints "CORA info (<topic>):" and the text, if the output `kind` of the active call is shown;
/// `time_s` is a duration the text states (format_duration), kept as a number in its record.
void print_info(const std::string &topic, const std::string &text, std::optional<bool> call = {},
                Output kind = Output::info, std::optional<double> time_s = {});

/// Prints "CORA result (<verdict>):" and the text, if the results of the active call are shown;
/// `time_s` as for print_info.
void print_result(ResultVerdict verdict, const std::string &text, std::optional<bool> call = {},
                  std::optional<double> time_s = {});

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
