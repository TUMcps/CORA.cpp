// terminal - how CORA++ prints: the block of a message, its colours, and when to use them
//
// Every line the library prints goes through here: the blocks of errors, warnings, infos and
// results ("CORA error (dimensionMismatch):" and the text under it, every line but the last after
// "│ ", the last after "╰ "), the tables (table.h) and, later, the display of objects and the
// progress line. Colour is only on the header line (error #FF3300, warning #FFAE4C, info and tables
// #4596FF, the verdicts in the colours of the plots' safe, unsafe and unknown sets); every border
// is the terminal's grey. It is used when the stream is a terminal, NO_COLOR is unset and TERM is
// not dumb, or when FORCE_COLOR is set; 24-bit with COLORTERM=truecolor, else the nearest of 256 or
// 16 colours. A light terminal (COLORFGBG, or CORA_THEME=light) gets each colour darker: its OKLCH
// lightness 0.233 lower, the same chroma and hue. Without UTF-8 the borders are "| " and "` ".
// With set_output(OutputFormat::json) (or CORA_OUTPUT=json) a message is one JSON object per line.
//
// Syntax:
//           set_output(OutputFormat::json);
//           OutputFormat format = output_format();
//           terminal::Style s = terminal::style(terminal::Stream::err);
//           terminal::Style s = terminal::detect(tty, encoding);
//           std::string text = terminal::render(message, s);
//           std::string text = terminal::render(message, s, language);
//           std::string text = terminal::block(header, role, lines, s);
//           std::string text = terminal::block(header_line, lines, s);
//           std::string text = terminal::paint(text, role, s);
//           std::string call = terminal::help_call(help, language);
//           terminal::write(terminal::Stream::out, text);
//           terminal::write_unhooked(terminal::Stream::out, text);
//           terminal::set_writer(terminal::Stream::out, write, style);
//           print_error(e);
//
// Inputs:
//           tty - whether the stream is a terminal
//           encoding - the encoding of the stream ("utf-8"); "" to read it from the locale
//           message - the record of a message (message.h)
//           language - the language of the help call under an error:
//             Language::cpp (default)     cora::help("LinearSys.reach")
//             Language::python            cora.help(LinearSys.reach)
//           header - the header line without its colon, "CORA table (training)"
//           role - the colour of the header, or of a text: a Role
//           lines - the lines under the header
//           header_line - a header line already painted, with its colon
//           write - what receives the text of a stream (the Python package: sys.stdout.write)
//           style - what gives the style of that stream
//           help - the arguments of help of a message, {"LinearSys.reach", "alg", "standard"}
//           e - an error to print on stderr
//
// Outputs:
//           format - OutputFormat::text (default) or OutputFormat::json
//           s - what the stream can show: colours, Unicode, a light background
//           text - the text to print, with the escape sequences of the style
//           call - the call of help, as the language writes it
//
// See also: cora/global/message.h, cora/global/verbose.h, cora/global/table.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB prints its messages in the colours of its command window.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cora {
// The output format -------------------------------------------------------------------------------

/// What the messages, tables and objects print as: text for people, or one JSON object per line.
enum class OutputFormat {
    /// The blocks and tables for people, coloured on a terminal.
    text,
    /// One JSON object per message, table row or object, never coloured.
    json,
};

/// Sets what messages, tables and objects print as, for the whole process.
void set_output(OutputFormat format);

/// Sets what messages, tables and objects print as, by name: "text" or "json".
void set_output(const std::string &format);

/// What messages and tables print as: set_output, else CORA_OUTPUT, else text.
OutputFormat output_format();

/// A duration in the unit that reads best, for running text: "420 µs", "830 ms", "3.1 s", "41 s",
/// "1 min 12 s", "2 h 05 min", "1 d 3 h", carried over at the limits (59.96 s is "1 min 0 s");
/// "–" if negative or undefined; "us", "-" without UTF-8. Tables keep "time" (HH:mm:ss).
std::string format_duration(double seconds);

/// Prints the block of an error on stderr (a JSON line with OutputFormat::json), for the catch of
/// a program's main.
void print_error(const Error &e);

namespace terminal {
// The streams and styles --------------------------------------------------------------------------

// The streams and styles --------------------------------------------------------------------------

/// The streams the library prints on.
enum class Stream {
    /// Infos, tables and results: standard output.
    out,
    /// Errors and warnings: standard error.
    err,
};

/// The colour or the look of a part of the text.
enum class Role {
    /// The header of an error, #FF3300.
    error,
    /// The header of a warning, #FFAE4C.
    warning,
    /// The header of an info or a table, #4596FF.
    info,
    /// A verified result, in the colour of the plots' safe sets.
    safe,
    /// A falsified result, in the colour of the plots' unsafe sets.
    unsafe,
    /// An open result, in the colour of the plots' unknown sets.
    unknown,
    /// A name or a call in help, in the blue of infos.
    code,
    /// A border of a block or a table, the terminal's grey.
    border,
    /// A heading or a label, bold.
    bold,
    /// A note of help, dimmed.
    dim,
};

/// What a stream can show.
struct Style {
    /// The colours: 0 (none), 16, 256 or 16777216 (24-bit).
    int colours = 0;
    /// Whether it can show the box characters (UTF-8).
    bool unicode = true;
    /// Whether the background is light, so that the colours are darker.
    bool light = false;
    /// Whether the stream is a terminal that takes escape sequences (the progress line redraws).
    bool tty = false;
};

/// The style of a stream that is a terminal or not, of an encoding, from the environment.
Style detect(bool tty, std::string_view encoding);

/// The style of a stream of the library: the one of its writer, else of stdout or stderr.
Style style(Stream stream);

/// The colour of a role as "#rrggbb" in a style (the darker one on a light background); "" for the
/// roles without a colour (border, bold, dim).
std::string colour_hex(Role role, bool light);

/// `text` in the colour or look of `role`, if the style has colours.
std::string paint(std::string_view text, Role role, const Style &style);

/// A header line in the colour of `role`, then the lines under it, the last after the corner.
std::string block(std::string_view header, Role role, const std::vector<std::string> &lines,
                  const Style &style);

/// A header line, already painted and with its colon, then the lines under it, the last after
/// the corner (the block of an object, whose header has two colours).
std::string block(std::string_view header_line, const std::vector<std::string> &lines,
                  const Style &style);

/// The block of a message: its header, its text, the line of its help call (in `language`), then
/// the lines of `trailer` dimmed (Python's traceback under an error).
std::string render(const Message &message, const Style &style, Language language = Language::cpp,
                   const std::vector<std::string> &trailer = {});

/// The call of help that a message's `help` arguments name, the call's name as a string:
/// cora::help("LinearSys.reach", "alg", "standard"), cora.help("LinearSys.reach", "alg").
std::string help_call(const std::vector<std::string> &help, Language language);

/// What an uncaught error prints before the program ends: its block, the header followed by
/// "cora::Error" dimmed, then the place of the user's call; its JSON line with OutputFormat::json.
std::string uncaught(const Error &error, const Style &style);

/// The message as the output format asks: its block in the style of the stream, or a JSON line.
std::string format(const Message &message, Stream stream, Language language = Language::cpp);

/// Prints text on a stream of the library; a progress line that is shown (progress.h) is cleared
/// first and drawn again after the text.
void write(Stream stream, std::string_view text);

/// Prints text on a stream of the library at once, whatever is shown. Library-internal: the
/// progress line draws itself with it.
void write_unhooked(Stream stream, std::string_view text);

/// What receives the text of a stream.
using Writer = std::function<void(std::string_view text)>;

/// Replaces the receiver of a stream and what gives its style (the Python package: sys.stdout);
/// empty ones restore stdout or stderr.
void set_writer(Stream stream, Writer write, std::function<Style()> style);

} // namespace terminal
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
