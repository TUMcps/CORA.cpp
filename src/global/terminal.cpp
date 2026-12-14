// terminal - the blocks of messages, their colours, and the detection of what a stream can show
//
// The colours are named colours of plot/color.cpp: error, highlight1, reachSet, safe, unsafe,
// unknown and muted (the borders). On a light background each but muted is its ":text" variant,
// darker (safe #78C57F is #2F7C3A). Without 24-bit colour the nearest of the 256 (or 16) colours of
// xterm is taken. A light background is CORA_THEME=light, else COLORFGBG, else the terminal's
// answer to an OSC 11 query (once per process, at most 50 ms, only with stdin and stdout on a
// terminal).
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
#include "cora/global/progress.h"
#include "global/help_text.h"
#include "global/stack_frames.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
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
#include <sys/poll.h>
#include <termios.h>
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

#ifndef _WIN32
/// The settings of the terminal on stdin, raw (no echo, no line buffer) while the guard lives and
/// restored when it ends, on every path.
struct RawMode {
    termios saved{};
    bool active = false;

    RawMode() {
        if (tcgetattr(STDIN_FILENO, &saved) != 0) {
            return;
        }
        termios raw = saved;
        raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        active = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
    }

    ~RawMode() {
        if (active) {
            tcsetattr(STDIN_FILENO, TCSANOW, &saved);
        }
    }

    RawMode(const RawMode &) = delete;
    RawMode &operator=(const RawMode &) = delete;
};

/// The terminal's answer to the OSC 11 query of its background, read within 50 ms; "" if none.
std::string aux_osc11_answer() {
    const RawMode raw;
    const std::string query = "\x1b]11;?\x1b\\";
    if (!raw.active || ::write(STDOUT_FILENO, query.data(), query.size()) < 0) {
        return "";
    }
    std::string answer;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (answer.find('\a') == std::string::npos && answer.find("\x1b\\") == std::string::npos) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              deadline - std::chrono::steady_clock::now())
                              .count();
        pollfd in{STDIN_FILENO, POLLIN, 0};
        std::array<char, 64> buffer{};
        const auto n = left > 0 && poll(&in, 1, static_cast<int>(left)) > 0
                           ? ::read(STDIN_FILENO, buffer.data(), buffer.size())
                           : 0;
        if (n <= 0) {
            break;
        }
        answer.append(buffer.data(), static_cast<std::size_t>(n));
    }
    return answer;
}
#endif

/// Whether an answer "rgb:RRRR/GGGG/BBBB" names a light background: luminance above one half.
bool aux_light_answer(const std::string &answer) {
    const std::size_t at = answer.find("rgb:");
    std::array<double, 3> c{};
    std::size_t from = at == std::string::npos ? answer.size() : at + 4;
    for (double &part : c) {
        std::size_t digits = 0;
        while (from + digits < answer.size() &&
               std::isxdigit(static_cast<unsigned char>(answer[from + digits]))) {
            ++digits;
        }
        if (digits == 0 || digits > 4) {
            return false;
        }
        part = static_cast<double>(std::stoul(answer.substr(from, digits), nullptr, 16)) /
               (std::pow(16.0, static_cast<double>(digits)) - 1);
        from += digits + 1;
    }
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 0.5;
}

/// The background by the OSC 11 query, asked once per process and only with stdin and stdout on a
/// terminal, not under CI or TERM=dumb, and not on Windows; dark without an answer.
bool aux_queried_light() {
#ifdef _WIN32
    return false;
#else
    static const bool light = [] {
        const bool ask = isatty(STDIN_FILENO) != 0 && isatty(STDOUT_FILENO) != 0 &&
                         aux_env("CI").empty() && aux_env("TERM") != "dumb";
        return ask && aux_light_answer(aux_osc11_answer());
    }();
    return light;
#endif
}

/// Whether the background is light: CORA_THEME=light|dark, else the background of COLORFGBG, else
/// the terminal's answer to the OSC 11 query.
bool aux_light() {
    const std::string theme = aux_lower(aux_env("CORA_THEME"));
    if (theme == "light" || theme == "dark") {
        return theme == "light";
    }
    const std::string fgbg = aux_env("COLORFGBG");
    if (fgbg.empty()) {
        return aux_queried_light();
    }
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

/// The name of the colour of a role (plot/color.cpp); "" for a role without one.
std::string aux_role_name(terminal::Role role) {
    switch (role) {
    case terminal::Role::error:
        return "CORA:error";
    case terminal::Role::warning:
        return "CORA:highlight1";
    case terminal::Role::info:
    case terminal::Role::code:
        return "CORA:reachSet";
    case terminal::Role::safe:
        return "CORA:safe";
    case terminal::Role::unsafe:
        return "CORA:unsafe";
    case terminal::Role::unknown:
        return "CORA:unknown";
    case terminal::Role::border:
        return "CORA:muted";
    default:
        return "";
    }
}

/// The colour of a role on the background of a style: its name, as text on white if light. The
/// muted grey reads on both backgrounds as it is (4.8:1 on white); darkened it nears the text.
Color aux_role_colour(terminal::Role role, bool light) {
    const bool darken = light && role != terminal::Role::border;
    return cora_color(aux_role_name(role) + (darken ? ":text" : ""));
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
    if (role == terminal::Role::bold) {
        return "\x1b[1m";
    }
    if (role == terminal::Role::dim) {
        return "\x1b[2m";
    }
    const Color c = aux_role_colour(role, style.light);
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
    s.tty = tty && escapes;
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

/// `json`, the record as one object, with the frames as a list of {function, file, line, module,
/// offset} appended.
std::string aux_json_frames(std::string json, const std::vector<cora::detail::Frame> &frames) {
    std::string list;
    for (const cora::detail::Frame &frame : frames) {
        list += std::string(list.empty() ? "" : ",") +
                "{\"function\":" + json_string(frame.function) +
                ",\"file\":" + (frame.file.empty() ? "null" : json_string(frame.file)) +
                ",\"line\":" + (frame.line > 0 ? std::to_string(frame.line) : "null") +
                ",\"module\":" + json_string(frame.module) +
                ",\"offset\":" + std::to_string(frame.offset) + "}";
    }
    json.insert(json.size() - 1, ",\"frames\":[" + list + "]");
    return json;
}

/// The lines under the text of an uncaught error: the empty line and the traceback of `frames`;
/// without frames the place of the user's call in the library, or nothing.
std::vector<std::string> aux_under(const Error &error,
                                   const std::vector<cora::detail::Frame> &frames) {
    // 1. no frame of the user: the place of the call, if the error knows it
    if (frames.empty()) {
        return error.place().empty() ? std::vector<std::string>{}
                                     : std::vector<std::string>{"", "at " + error.place() + " in " +
                                                                        error.record().call};
    }
    // 2. else the frames, the outermost first
    std::vector<std::string> under = {"", "Traceback (most recent call last):"};
    for (const cora::detail::Frame &frame : frames) {
        under.push_back("  " + cora::detail::frame_line(frame));
    }
    // 3. result
    return under;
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

/// The units of format_duration, from the smallest: a count per second, the count below which
/// the unit is used, and how the count is shown.
struct DurationUnit {
    double per_second;
    long long below;
    int form; // 0 µs, 1 ms, 2 tenths of s, 3 s, 4 min s, 5 h min, 6 d h
};

/// A rounded count of a unit of format_duration as text.
std::string aux_duration_text(long long n, int form, bool unicode) {
    char out[48];
    // the form of the unit: one count, a fraction, or two units
    switch (form) {
    case 0:
        std::snprintf(out, sizeof out, "%lld %s", n, unicode ? "\u00b5s" : "us");
        break;
    case 1:
        std::snprintf(out, sizeof out, "%lld ms", n);
        break;
    case 2:
        std::snprintf(out, sizeof out, "%lld.%lld s", n / 10, n % 10);
        break;
    case 3:
        std::snprintf(out, sizeof out, "%lld s", n);
        break;
    // two units: minutes and seconds, hours and minutes, days and hours
    case 4:
        std::snprintf(out, sizeof out, "%lld min %lld s", n / 60, n % 60);
        break;
    case 5:
        std::snprintf(out, sizeof out, "%lld h %02lld min", n / 60, n % 60);
        break;
    default:
        std::snprintf(out, sizeof out, "%lld d %lld h", n / 24, n % 24);
    }
    return out;
}

/// A non-negative finite duration in the first unit whose rounded count is below its limit, so
/// that a count rounded up to the limit carries over into the next unit.
std::string aux_duration(double seconds, bool unicode) {
    static constexpr std::array<DurationUnit, 7> units = {{{1e6, 1000, 0},
                                                           {1e3, 1000, 1},
                                                           {10.0, 100, 2},
                                                           {1.0, 60, 3},
                                                           {1.0, 3600, 4},
                                                           {1.0 / 60, 1440, 5},
                                                           {1.0 / 3600, 0, 6}}};
    for (std::size_t k = 0; k + 1 < units.size(); ++k) {
        const long long n = std::llround(seconds * units[k].per_second);
        if (n < units[k].below) {
            return aux_duration_text(n, units[k].form, unicode);
        }
    }
    // days and hours have no limit
    const DurationUnit &last = units.back();
    return aux_duration_text(std::llround(seconds * last.per_second), last.form, unicode);
}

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

std::string format_duration(double seconds) {
    // 1. the look of standard output: "µs" and "–" need UTF-8
    const bool unicode = terminal::style(terminal::Stream::out).unicode;
    // 2. none for a negative or undefined duration
    if (!(seconds >= 0) || !std::isfinite(seconds)) {
        return unicode ? "\u2013" : "-";
    }
    // 3. result: the count of the unit that reads best
    return aux_duration(seconds, unicode);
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
    return {on ? aux_depth(force) : 0, aux_utf8(encoding), aux_light(), tty};
}

Style style(Stream stream) {
    // 1. the writer that replaced the stream
    const Sink sink = aux_sink(stream);
    // 2. result: its style, else that of stdout or stderr
    return sink.style ? sink.style() : aux_console_style(stream);
}

std::string colour_hex(Role role, bool light) {
    // 1. the name of the colour of the role, if it has one
    const std::string name = aux_role_name(role);
    // 2. result: as text on white on a light background
    return name.empty() ? "" : aux_role_colour(role, light).hex();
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
    // 1. result: the header line in the colour of the role, then the lines
    return block(paint(std::string(header) + ":", role, style), lines, style);
}

std::string block(std::string_view header_line, const std::vector<std::string> &lines,
                  const Style &style) {
    // 1. the header line
    std::string out = std::string(header_line) + "\n";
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
    // 1. the user's frames, all of them with CORA_TRACEBACK=full
    const std::vector<cora::detail::Frame> frames =
        cora::detail::user_frames(error.frames(), aux_env("CORA_TRACEBACK") == "full");
    // 2. a JSON line for programs, with the frames
    if (output_format() == OutputFormat::json) {
        return aux_json_frames(error.record().json(), frames) + "\n";
    }
    // 3. the frames under the text, as Python's traceback is; else the place of the user's call
    const std::vector<std::string> under = aux_under(error, frames);
    // 4. result: the block, "cora::Error" dimmed after the header
    std::string out = render(error.record(), style, Language::cpp, under);
    return out.insert(out.find('\n'), "  " + paint("cora::Error", Role::dim, style));
}

std::string format(const Message &message, Stream stream, Language language) {
    // 1. result: a JSON line for programs, else the block in the style of the stream
    return output_format() == OutputFormat::json ? message.json() + "\n"
                                                 : render(message, style(stream), language);
}


// The streams -------------------------------------------------------------------------------------

void write(Stream stream, std::string_view text) {
    // 1. a progress line that is shown makes room for the text, and takes it
    if (!cora::detail::progress_write(stream, text)) {
        write_unhooked(stream, text);
    }
}

void write_unhooked(Stream stream, std::string_view text) {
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
