// terminal - the blocks of messages, their colours, and the detection of what a stream can show
//
// The colours are the named colours of the plots (plot/color.cpp) and the red of the logo. On a
// light background each is darker: the lightness of OKLCH 0.233 lower at the same chroma and hue
// (the chroma lowered until the colour is in sRGB), which turns safe #78C57F into #2F7C3A, unsafe
// #F18D91 into #A2464D and unknown #E1BE5C into #957609. Without 24-bit colour the nearest of the
// 256 (or 16) colours of xterm is taken.
//
// Syntax:
//           terminal::Style s = terminal::detect(tty, encoding);
//           std::string text = terminal::render(message, s);
//
// See also: cora/global/terminal.h, cora/global/plot/color.h

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB prints its messages in the colours of its command window.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/terminal.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/plot/color.h"
#include "global/help_text.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace cora::plotting;

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The environment ---------------------------------------------------------------------------------

/// The value of an environment variable, "" if it is unset.
std::string aux_env(const char *name) {
    const char *value = std::getenv(name); // NOLINT(concurrency-mt-unsafe): read, never set here
    return value == nullptr ? "" : value;
}

/// `text` in lower case.
std::string aux_lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

/// Whether an encoding (or, if "", the locale of the environment) is UTF-8.
bool aux_utf8(std::string_view encoding) {
    std::string name = aux_lower(encoding);
    if (name.empty()) {
        for (const char *variable : {"LC_ALL", "LC_CTYPE", "LANG"}) {
            name = aux_lower(aux_env(variable));
            if (!name.empty()) {
                break;
            }
        }
    }
    return name.find("utf-8") != std::string::npos || name.find("utf8") != std::string::npos;
}

/// Whether the background is light: CORA_THEME=light|dark, else the background of COLORFGBG.
bool aux_light() {
    const std::string theme = aux_lower(aux_env("CORA_THEME"));
    if (theme == "light" || theme == "dark") {
        return theme == "light";
    }
    const std::string fgbg = aux_env("COLORFGBG");
    const std::string background = fgbg.substr(fgbg.rfind(';') + 1);
    return background == "7" || background == "15";
}

/// The colours a terminal shows: FORCE_COLOR=2|3, COLORTERM, TERM, else 16.
int aux_depth(const std::string &force) {
    const std::string colorterm = aux_lower(aux_env("COLORTERM"));
    if (force == "3" || colorterm == "truecolor" || colorterm == "24bit" ||
        !aux_env("WT_SESSION").empty()) {
        return 16777216;
    }
    if (force == "2" || aux_env("TERM").find("256") != std::string::npos) {
        return 256;
    }
    return 16;
}


// The colours -------------------------------------------------------------------------------------

/// A colour in OKLab.
struct Lab {
    double l, a, b;
};

/// sRGB in [0, 1] to linear light, and back.
double aux_linear(double c) {
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

double aux_gamma(double c) {
    return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1 / 2.4) - 0.055;
}

/// sRGB to OKLab (Ottosson 2020).
Lab aux_oklab(const Color &c) {
    const double r = aux_linear(c.r), g = aux_linear(c.g), b = aux_linear(c.b);
    const double l = std::cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const double m = std::cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const double s = std::cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return {0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s};
}

/// OKLab to linear sRGB, which may lie outside [0, 1].
std::array<double, 3> aux_linear_rgb(const Lab &c) {
    const double l = std::pow(c.l + 0.3963377774 * c.a + 0.2158037573 * c.b, 3);
    const double m = std::pow(c.l - 0.1055613458 * c.a - 0.0638541728 * c.b, 3);
    const double s = std::pow(c.l - 0.0894841775 * c.a - 1.2914855480 * c.b, 3);
    return {4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s};
}

/// The colour for a light background: the lightness 0.233 lower, the chroma lowered into sRGB.
Color aux_darker(const Color &c) {
    Lab lab = aux_oklab(c);
    lab.l -= 0.233;
    for (int step = 0; step < 100; ++step) {
        const std::array<double, 3> rgb = aux_linear_rgb(lab);
        const double edge = 1e-9; // NOLINT(tolerance): the rounding at the edge of sRGB
        if (std::all_of(rgb.begin(), rgb.end(),
                        [edge](double v) { return v >= -edge && v <= 1 + edge; })) {
            return {aux_gamma(std::clamp(rgb[0], 0.0, 1.0)),
                    aux_gamma(std::clamp(rgb[1], 0.0, 1.0)),
                    aux_gamma(std::clamp(rgb[2], 0.0, 1.0))};
        }
        lab.a *= 0.98;
        lab.b *= 0.98;
    }
    return {0.0, 0.0, 0.0};
}

/// The colour of a role on a dark background; false for a role without one.
bool aux_role_colour(terminal::Role role, Color &out) {
    switch (role) {
    case terminal::Role::error:
        out = Color(1.0, 0.2, 0.0); // the red of the CORA logo, #FF3300
        return true;
    case terminal::Role::warning:
        out = cora_color("CORA:highlight1");
        return true;
    case terminal::Role::info:
    case terminal::Role::code:
        out = cora_color("CORA:reachSet");
        return true;
    case terminal::Role::safe:
        out = cora_color("CORA:safe");
        return true;
    case terminal::Role::unsafe:
        out = cora_color("CORA:unsafe");
        return true;
    case terminal::Role::unknown:
        out = cora_color("CORA:unknown");
        return true;
    default:
        return false;
    }
}

/// The byte of a component in [0, 1].
int aux_byte(double v) { return static_cast<int>(std::lround(std::clamp(v, 0.0, 1.0) * 255)); }

/// The squared distance of two colours in bytes.
int aux_distance(const std::array<int, 3> &x, const std::array<int, 3> &y) {
    const int r = x[0] - y[0], g = x[1] - y[1], b = x[2] - y[2];
    return r * r + g * g + b * b;
}

/// The nearest colour of xterm's 256: the 6x6x6 cube or the 24 greys.
int aux_nearest_256(const std::array<int, 3> &c) {
    static constexpr std::array<int, 6> levels = {0, 95, 135, 175, 215, 255};
    int best = 16, best_distance = 1 << 30;
    for (int i = 0; i < 216; ++i) {
        const std::array<int, 3> cube = {levels[i / 36], levels[(i / 6) % 6], levels[i % 6]};
        if (aux_distance(c, cube) < best_distance) {
            best_distance = aux_distance(c, cube);
            best = 16 + i;
        }
    }
    for (int i = 0; i < 24; ++i) {
        const int v = 8 + 10 * i;
        if (aux_distance(c, {v, v, v}) < best_distance) {
            best_distance = aux_distance(c, {v, v, v});
            best = 232 + i;
        }
    }
    return best;
}

/// The SGR code of the nearest of the 16 colours of xterm (30-37, 90-97).
int aux_nearest_16(const std::array<int, 3> &c) {
    // the normal colours (30-37), then the bright ones (90-97)
    static constexpr std::array<std::array<int, 3>, 16> palette = {{{0, 0, 0},
                                                                    {205, 0, 0},
                                                                    {0, 205, 0},
                                                                    {205, 205, 0},
                                                                    {0, 0, 238},
                                                                    {205, 0, 205},
                                                                    {0, 205, 205},
                                                                    {229, 229, 229},
                                                                    {127, 127, 127},
                                                                    {255, 0, 0},
                                                                    {0, 255, 0},
                                                                    {255, 255, 0},
                                                                    {92, 92, 255},
                                                                    {255, 0, 255},
                                                                    {0, 255, 255},
                                                                    {255, 255, 255}}};
    // the nearest of them
    int best = 0;
    for (int i = 1; i < 16; ++i) {
        if (aux_distance(c, palette[i]) < aux_distance(c, palette[best])) {
            best = i;
        }
    }
    return best < 8 ? 30 + best : 90 + best - 8;
}

/// The escape sequence that starts the look of a role, "" for none.
std::string aux_start(terminal::Role role, const terminal::Style &style) {
    if (style.colours == 0) {
        return "";
    }
    if (role == terminal::Role::border) {
        return "\x1b[90m";
    }
    if (role == terminal::Role::bold) {
        return "\x1b[1m";
    }
    if (role == terminal::Role::dim) {
        return "\x1b[2m";
    }
    Color c(0.0, 0.0, 0.0);
    aux_role_colour(role, c);
    c = style.light ? aux_darker(c) : c;
    const std::array<int, 3> rgb = {aux_byte(c.r), aux_byte(c.g), aux_byte(c.b)};
    if (style.colours > 256) {
        return "\x1b[38;2;" + std::to_string(rgb[0]) + ";" + std::to_string(rgb[1]) + ";" +
               std::to_string(rgb[2]) + "m";
    }
    if (style.colours == 256) {
        return "\x1b[38;5;" + std::to_string(aux_nearest_256(rgb)) + "m";
    }
    return "\x1b[" + std::to_string(aux_nearest_16(rgb)) + "m";
}


// The streams -------------------------------------------------------------------------------------

/// The writer and the style of a stream, replaced by the Python package.
struct Sink {
    terminal::Writer write;
    std::function<terminal::Style()> style;
};

std::mutex &aux_sink_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::array<Sink, 2> &aux_sinks() {
    static std::array<Sink, 2> sinks;
    return sinks;
}

/// The sink of a stream, copied under the lock (the call itself is made without it).
Sink aux_sink(terminal::Stream stream) {
    const std::lock_guard<std::mutex> lock(aux_sink_mutex());
    return aux_sinks()[static_cast<int>(stream)];
}

/// Whether stdout (or stderr) is a terminal; on Windows, one that takes escape sequences.
bool aux_tty(terminal::Stream stream, bool &escapes) {
    const int fd = stream == terminal::Stream::out ? 1 : 2;
#ifdef _WIN32
    if (_isatty(fd) == 0) {
        return false;
    }
    HANDLE handle = GetStdHandle(fd == 1 ? STD_OUTPUT_HANDLE : STD_ERROR_HANDLE);
    DWORD mode = 0;
    escapes = GetConsoleMode(handle, &mode) != 0 &&
              ((mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 ||
               SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0);
    return true;
#else
    escapes = true;
    return isatty(fd) != 0;
#endif
}

/// The encoding of the console: "utf-8" if its code page is UTF-8; elsewhere the locale's ("").
std::string aux_console_encoding() {
#ifdef _WIN32
    return GetConsoleOutputCP() == CP_UTF8 ? "utf-8" : "cp";
#else
    return "";
#endif
}

/// The style of stdout or stderr: a terminal, and one that takes escape sequences.
terminal::Style aux_console_style(terminal::Stream stream) {
    bool escapes = false;
    const bool tty = aux_tty(stream, escapes);
    terminal::Style s = terminal::detect(tty, aux_console_encoding());
    s.colours = escapes ? s.colours : 0;
    return s;
}

/// The lines of a text.
std::vector<std::string> aux_lines(const std::string &text) {
    std::vector<std::string> lines;
    std::size_t at = 0;
    while (at <= text.size()) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        lines.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    return lines;
}

/// The colour of a message's header: of its kind, a result's of its verdict.
terminal::Role aux_role_of(const Message &message) {
    if (message.kind == MessageKind::result) {
        return message.id == "verified"    ? terminal::Role::safe
               : message.id == "falsified" ? terminal::Role::unsafe
                                           : terminal::Role::unknown;
    }
    return message.kind == MessageKind::error     ? terminal::Role::error
           : message.kind == MessageKind::warning ? terminal::Role::warning
                                                  : terminal::Role::info;
}

/// The output format set by set_output: -1 for none, else the OutputFormat.
std::atomic<int> &aux_output() {
    static std::atomic<int> format{-1};
    return format;
}

/// The handler of std::terminate before the library's.
std::terminate_handler aux_previous_terminate = nullptr;

/// std::terminate: an uncaught cora::Error prints its block on stderr, then the program aborts;
/// anything else goes to the handler before.
[[noreturn]] void aux_terminate() {
    try {
        if (const std::exception_ptr thrown = std::current_exception()) {
            std::rethrow_exception(thrown);
        }
    } catch (const Error &error) {
        terminal::write(terminal::Stream::err,
                        terminal::uncaught(error, terminal::style(terminal::Stream::err)));
        std::abort();
    } catch (...) { // NOLINT(bugprone-empty-catch): not a cora::Error, for the handler before
    }
    if (aux_previous_terminate != nullptr) {
        aux_previous_terminate();
    }
    std::abort();
}

/// The library's handler, installed when the library is loaded.
const bool aux_terminate_installed = [] {
    aux_previous_terminate = std::set_terminate(&aux_terminate);
    return true;
}();

} // namespace


// ===========================================  MAIN  =========================================== //

// The output format -------------------------------------------------------------------------------

void set_output(OutputFormat format) {
    // 1. the format, for every thread
    aux_output() = static_cast<int>(format);
}

void set_output(const std::string &format) {
    // 1. one of the two names
    if (format != "text" && format != "json") {
        CORA_FAIL(Error::wrong_value,
                  "unknown output format '" + format + "'; use \"text\" or \"json\"");
    }
    // 2. the format
    set_output(format == "json" ? OutputFormat::json : OutputFormat::text);
}

OutputFormat output_format() {
    // 1. the one set
    const int set = aux_output();
    // 2. result: it, else CORA_OUTPUT=json, else text
    return set >= 0                                      ? static_cast<OutputFormat>(set)
           : aux_lower(aux_env("CORA_OUTPUT")) == "json" ? OutputFormat::json
                                                         : OutputFormat::text;
}

void print_error(const Error &e) {
    // 1. the block of the record, or its JSON line, on stderr
    terminal::write(terminal::Stream::err, terminal::format(e.record(), terminal::Stream::err));
}

namespace terminal {
// The style ---------------------------------------------------------------------------------------

Style detect(bool tty, std::string_view encoding) {
    // 1. colour: forced by FORCE_COLOR, else on a terminal without NO_COLOR and TERM=dumb
    const std::string force = aux_env("FORCE_COLOR");
    const bool forced = !force.empty() && force != "0" && aux_lower(force) != "false";
    const bool on = forced || (tty && aux_env("NO_COLOR").empty() && aux_env("TERM") != "dumb");
    // 2. result: the colours, Unicode and the background
    return {on ? aux_depth(force) : 0, aux_utf8(encoding), aux_light()};
}

Style style(Stream stream) {
    // 1. the writer that replaced the stream
    const Sink sink = aux_sink(stream);
    // 2. result: its style, else that of stdout or stderr
    return sink.style ? sink.style() : aux_console_style(stream);
}

std::string colour_hex(Role role, bool light) {
    // 1. the colour of the role, if it has one
    Color c(0.0, 0.0, 0.0);
    const bool coloured = aux_role_colour(role, c);
    // 2. result: darker on a light background
    return !coloured ? "" : (light ? aux_darker(c) : c).hex();
}

std::string paint(std::string_view text, Role role, const Style &style) {
    // 1. the start of the look, if the style has colours
    const std::string start = aux_start(role, style);
    // 2. result: the text, closed by a reset
    return start.empty() || text.empty() ? std::string(text)
                                         : start + std::string(text) + "\x1b[0m";
}


// The blocks --------------------------------------------------------------------------------------

std::string block(std::string_view header, Role role, const std::vector<std::string> &lines,
                  const Style &style) {
    // 1. the header line in the colour of the role
    std::string out = paint(std::string(header) + ":", role, style) + "\n";
    // 2. the pipe and the corner, grey, in Unicode or ASCII
    const std::string pipe = paint(style.unicode ? "│" : "|", Role::border, style);
    const std::string corner = paint(style.unicode ? "╰" : "`", Role::border, style);
    // 3. every line after the pipe and a space (an empty one bare), the last after the corner
    for (std::size_t i = 0; i < lines.size(); ++i) {
        out += (i + 1 == lines.size() ? corner : pipe) + (lines[i].empty() ? "" : " " + lines[i]) +
               "\n";
    }
    // 4. result
    return out;
}

std::string help_call(const std::vector<std::string> &help, Language language) {
    // 1. the function as the language passes it, then the argument and the entry as strings
    std::string args = detail::function_argument(help.front());
    // 2. the argument and the entry as strings
    for (std::size_t k = 1; k < help.size(); ++k) {
        args += ", \"" + help[k] + "\"";
    }
    // 3. result: cora.help(...) or cora::help(...)
    return detail::help_call(language, args);
}

std::string render(const Message &message, const Style &style, Language language,
                   const std::vector<std::string> &trailer) {
    // 1. the header: the kind, and the id in parentheses
    const std::string header =
        std::string("CORA ") + kind_name(message.kind) + " (" + message.id + ")";
    // 2. the lines of the text, the names in front of the first
    std::vector<std::string> lines = aux_lines(message.line());
    // 3. the line of the help call, in the colour of code
    if (!message.help.empty()) {
        lines.push_back("help: " + paint(help_call(message.help, language), Role::code, style));
    }
    // 4. the trailer, dimmed
    for (const std::string &line : trailer) {
        lines.push_back(line.empty() ? line : paint(line, Role::dim, style));
    }
    // 5. result: the header in the colour of the kind, a result's of its verdict
    return block(header, aux_role_of(message), lines, style);
}

std::string uncaught(const Error &error, const Style &style) {
    // 1. a JSON line for programs
    if (output_format() == OutputFormat::json) {
        return error.record().json() + "\n";
    }
    // 2. the place of the user's call under the text, as Python's frames are
    const std::vector<std::string> place =
        error.place().empty()
            ? std::vector<std::string>{}
            : std::vector<std::string>{"", "at " + error.place() + " in " + error.record().call};
    // 3. result: the block, "cora::Error" dimmed after the header
    std::string out = render(error.record(), style, Language::cpp, place);
    return out.insert(out.find('\n'), "  " + paint("cora::Error", Role::dim, style));
}

std::string format(const Message &message, Stream stream, Language language) {
    // 1. result: a JSON line for programs, else the block in the style of the stream
    return output_format() == OutputFormat::json ? message.json() + "\n"
                                                 : render(message, style(stream), language);
}


// The streams -------------------------------------------------------------------------------------

void write(Stream stream, std::string_view text) {
    // 1. the writer that replaced the stream
    const Sink sink = aux_sink(stream);
    // 2. the text to it, else to stdout or stderr at once
    if (sink.write) {
        sink.write(text);
    } else {
        (stream == Stream::out ? std::cout : std::cerr) << text << std::flush;
    }
}

void set_writer(Stream stream, Writer write, std::function<Style()> style) {
    // 1. the sink, replaced under the lock
    const std::lock_guard<std::mutex> lock(aux_sink_mutex());
    aux_sinks()[static_cast<int>(stream)] = {std::move(write), std::move(style)};
}

} // namespace terminal
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
