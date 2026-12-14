// test_terminal - the blocks of messages, their colours, the detection, JSON and durations

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB prints its messages in the colours of its command window.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/terminal.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <stdlib.h>    // posix_openpt, grantpt, unlockpt, ptsname, setenv, unsetenv
#include <sys/ioctl.h> // IWYU pragma: keep (TIOCSCTTY)
#include <sys/poll.h>  // pollfd, POLLIN, poll
#include <sys/types.h> // pid_t
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace cora;
using namespace cora::terminal;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Removes the variables the detection reads, so that a test sets only its own.
void aux_clean_env() {
    for (const char *name : {"NO_COLOR", "FORCE_COLOR", "TERM", "COLORTERM", "WT_SESSION",
                             "COLORFGBG", "CORA_THEME", "CORA_OUTPUT", "LC_ALL", "LC_CTYPE"}) {
        test::unset_env(name);
    }
    test::set_env("LANG", "en_US.UTF-8");
}

/// The distance of two "#rrggbb" colours: the largest difference of a component.
int aux_hex_distance(const std::string &a, const std::string &b) {
    int worst = 0;
    for (int i = 1; i < 7; i += 2) {
        const int x = std::stoi(a.substr(i, 2), nullptr, 16);
        const int y = std::stoi(b.substr(i, 2), nullptr, 16);
        worst = std::max(worst, std::abs(x - y));
    }
    return worst;
}

/// When colour is used: a terminal without NO_COLOR and TERM=dumb, or FORCE_COLOR.
void colour_only_on_a_terminal() {
    aux_clean_env();
    check(detect(false, "utf-8").colours == 0, "no colour when the stream is no terminal");
    check(detect(true, "utf-8").colours == 16, "16 colours on a plain terminal");
    test::set_env("NO_COLOR", "1");
    check(detect(true, "utf-8").colours == 0, "NO_COLOR switches colour off");
    test::set_env("FORCE_COLOR", "1");
    // FORCE_COLOR beats the terminal and NO_COLOR
    check(detect(false, "utf-8").colours == 16, "FORCE_COLOR switches it on");
    test::set_env("FORCE_COLOR", "0");
    check(detect(true, "utf-8").colours == 0, "FORCE_COLOR=0 forces nothing");
    aux_clean_env();
    // the depth from TERM, COLORTERM and FORCE_COLOR
    test::set_env("TERM", "dumb");
    check(detect(true, "utf-8").colours == 0, "TERM=dumb has no colour");
    test::set_env("TERM", "xterm-256color");
    check(detect(true, "utf-8").colours == 256, "256 colours from TERM");
    test::set_env("COLORTERM", "truecolor");
    check(detect(true, "utf-8").colours == 16777216, "24-bit colour from COLORTERM");
    aux_clean_env();
    test::set_env("FORCE_COLOR", "3");
    check(detect(false, "").colours == 16777216, "FORCE_COLOR=3 is 24-bit");
    test::set_env("FORCE_COLOR", "2");
    check(detect(false, "").colours == 256, "FORCE_COLOR=2 is 256 colours");
    aux_clean_env();
}

/// Unicode where the encoding (or the locale) is UTF-8; a light background from the environment.
void unicode_and_background() {
    aux_clean_env();
    check(detect(false, "UTF-8").unicode && detect(false, "utf8").unicode, "UTF-8 streams");
    check(!detect(false, "cp1252").unicode && !detect(false, "ascii").unicode, "other encodings");
    check(detect(false, "").unicode, "the locale's UTF-8");
    test::set_env("LANG", "C");
    check(!detect(false, "").unicode, "LANG=C has no Unicode");
    test::set_env("LC_ALL", "de_DE.utf8");
    check(detect(false, "").unicode, "LC_ALL comes before LANG");
    aux_clean_env();
    check(!detect(false, "").light, "dark without a hint");
    test::set_env("COLORFGBG", "0;15");
    check(detect(false, "").light, "COLORFGBG with a white background");
    test::set_env("COLORFGBG", "15;0");
    check(!detect(false, "").light, "COLORFGBG with a black background");
    test::set_env("CORA_THEME", "light");
    check(detect(false, "").light, "CORA_THEME=light comes first");
    aux_clean_env();
}

/// The colours: CORA's, and darker ones on a light background, by the rule of OKLCH.
void the_colours() {
    check(colour_hex(Role::error, false) == "#ff3300", "the red of the logo");
    check(colour_hex(Role::warning, false) == "#ffae4c", "the warning is highlight1");
    check(colour_hex(Role::info, false) == "#4596ff" && colour_hex(Role::code, false) == "#4596ff",
          "infos and code are reachSet");
    check(colour_hex(Role::safe, false) == "#78c57f" &&
              colour_hex(Role::unsafe, false) == "#f18d91" &&
              colour_hex(Role::unknown, false) == "#e1be5c",
          "the verdicts are safe, unsafe and unknown");
    check(aux_hex_distance(colour_hex(Role::safe, true), "#2f7c3a") <= 3 &&
              aux_hex_distance(colour_hex(Role::unsafe, true), "#a2464d") <= 3 &&
              aux_hex_distance(colour_hex(Role::unknown, true), "#957609") <= 3,
          "the darker shades of the verdicts, as decided");
    check(colour_hex(Role::muted, false) == "#6b7280" && colour_hex(Role::muted, true) == "#6b7280",
          "muted is CORA:muted on both backgrounds");
    check(colour_hex(Role::bold, true).empty(), "bold has no colour");
    check(aux_hex_distance(colour_hex(Role::error, true), "#ff3300") > 40,
          "the red is darker on a light background (its chroma kept inside sRGB)");
}

/// paint: the escape sequence of each depth and look, nothing without colour.
void painting() {
    const Style none{0, true, false}, c16{16, true, false}, c256{256, true, false};
    const Style c24{16777216, true, false};
    check(paint("x", Role::error, none) == "x", "no colour: the text alone");
    check(paint("x", Role::info, c24) == "\x1b[38;2;69;150;255mx\x1b[0m", "24-bit");
    check(paint("x", Role::info, c256) == "\x1b[38;5;69mx\x1b[0m", "the nearest of 256");
    check(paint("x", Role::error, c16) == "\x1b[91mx\x1b[0m", "the nearest of 16");
    check(paint("x", Role::muted, c16) == "\x1b[90mx\x1b[0m", "the border is grey");
    // every colour of the palette, on both backgrounds, is a code of the 256 colours of xterm
    for (const Role role : {Role::error, Role::warning, Role::info, Role::safe, Role::unsafe,
                            Role::unknown, Role::code, Role::muted}) {
        for (const bool light : {false, true}) {
            const std::string text = paint("x", role, Style{256, true, light});
            const int code = std::stoi(text.substr(text.find("38;5;") + 5));
            check(code >= 16 && code <= 255, "the 256 colours: a code of the cube or the greys");
        }
    }
    check(paint("x", Role::muted, c24) == "\x1b[38;2;107;114;128mx\x1b[0m", "muted is CORA:muted");
    check(paint("x", Role::bold, c256) == "\x1b[1mx\x1b[0m" &&
              paint("x", Role::muted, c256) == "\x1b[38;5;243mx\x1b[0m",
          "bold, and muted in the 256 colours");
    check(paint("", Role::error, c24).empty(), "an empty text stays empty");
    check(paint("x", Role::unknown, Style{256, true, true}).starts_with("\x1b[38;5;"),
          "a darker shade on a light background");
    check(paint("x", Role::warning, Style{256, true, false}) == "\x1b[38;5;215mx\x1b[0m",
          "the orange of the warning in 256 colours");
}

/// The blocks: the header coloured, the pipe and the corner grey; ASCII without Unicode.
void the_blocks() {
    const Style plain{0, true, false}, ascii{0, false, false}, colour{16, true, false};
    check(block("CORA info (x)", Role::info, {"a", "b"}, plain) == "CORA info (x):\n│ a\n╰ b\n",
          "the pipe and the corner");
    check(block("CORA info (x)", Role::info, {"a", "b"}, ascii) == "CORA info (x):\n| a\n` b\n",
          "the ASCII fallback");
    check(block("CORA info (x)", Role::info, {"a"}, colour) ==
              "\x1b[94mCORA info (x):\x1b[0m\n\x1b[90m╰\x1b[0m a\n",
          "colour only on the header, the corner grey");
    const Message verified{MessageKind::result, "verified", "", "", "safe", {}};
    const Message falsified{MessageKind::result, "falsified", "", "", "unsafe", {}};
    const Message unknown{MessageKind::result, "unknown", "", "", "open", {}};
    const Style c24{16777216, true, false};
    check(render(verified, c24).starts_with("\x1b[38;2;120;197;127m"), "verified is safe");
    check(render(falsified, c24).starts_with("\x1b[38;2;241;141;145m"), "falsified is unsafe");
    check(render(unknown, c24).starts_with("\x1b[38;2;225;190;92m"), "unknown is unknown");
    const Message warning{MessageKind::warning, "approximation", "Zonotope.mink_diff", "", "t", {}};
    check(render(warning, plain) == "CORA warning (approximation):\n╰ Zonotope.mink_diff: t\n",
          "the block of a warning");
}

/// The output format: set_output, else CORA_OUTPUT, else text; JSON lines carry no colour.
void the_output_format() {
    aux_clean_env();
    check(output_format() == OutputFormat::text, "text by default");
    test::set_env("CORA_OUTPUT", "json");
    check(output_format() == OutputFormat::json, "CORA_OUTPUT=json");
    set_output("text");
    check(output_format() == OutputFormat::text, "set_output comes before the environment");
    // an uncaught error in the JSON format is the record on one line
    set_output(OutputFormat::json);
    const Error refused(Error::wrong_value, "t");
    const std::string line = uncaught(refused, detect(false, ""));
    const std::string record = refused.record().json();
    check(line.starts_with(record.substr(0, record.size() - 1) + ",\"frames\":[") &&
              line.ends_with("]}\n") && line.find('\n') == line.size() - 1,
          "an uncaught error is one JSON line in the JSON format: the record and its frames");
    set_output("text");
    // the same format for a message
    set_output(OutputFormat::json);
    const Message m{MessageKind::info, "example", "", "", "t", {}};
    check(format(m, Stream::out) == m.json() + "\n", "a JSON line");
    set_output("text");
    check(format(m, Stream::out) == "CORA info (example):\n╰ t\n" ||
              format(m, Stream::out) == "CORA info (example):\n` t\n",
          "the block, plain where stdout is no terminal");
    check(test::raises([] { set_output("yaml"); }, Error::wrong_value), "an unknown format");
    aux_clean_env();
}

/// The streams: stdout and stderr, or a writer with its own style; print_error on stderr.
void the_streams() {
    std::string got;
    set_writer(
        Stream::err, [&got](std::string_view text) { got += text; },
        [] { return Style{16777216, false, false}; });
    check(style(Stream::err).colours == 16777216 && !style(Stream::err).unicode,
          "the style of the writer");
    // print_error: the coloured block, then the JSON line
    print_error(Error(Error::wrong_value, "a text"));
    check(got.starts_with("\x1b[38;2;255;51;0mCORA error (wrongValue):\x1b[0m\n") &&
              got.ends_with("\x1b[38;2;107;114;128m`\x1b[0m a text\n"),
          "print_error writes the coloured block");
    set_output(OutputFormat::json);
    got.clear();
    print_error(Error(Error::wrong_value, "a text"));
    check(got.starts_with("{\"kind\":\"error\",\"id\":\"" +
                          std::string(Error::identifier(Error::wrong_value)).substr(5) + "\"") &&
              got.ends_with("}\n"),
          "print_error as a JSON line");
    set_output(OutputFormat::text);
    set_writer(Stream::err, {}, {});
    std::ostringstream err;
    std::streambuf *old = std::cerr.rdbuf(err.rdbuf());
    write(Stream::err, "to stderr");
    std::cerr.rdbuf(old);
    check(err.str() == "to stderr", "without a writer, stderr");
    check(style(Stream::out).colours >= 0, "the style of stdout");
}

/// format_duration on standard output of a style: UTF-8 or not.
std::string aux_duration(double seconds, bool unicode) {
    set_writer(
        Stream::out, [](std::string_view) {}, [unicode] { return Style{0, unicode, false}; });
    const std::string text = format_duration(seconds);
    set_writer(Stream::out, {}, {});
    return text;
}

void the_durations() {
    // every unit, below and at the limit to the next one (rounded up, it carries over)
    const std::vector<std::pair<double, std::string>> cases = {
        {0.0, "0 \u00b5s"},      {0.00042, "420 \u00b5s"}, {0.0009994, "999 \u00b5s"},
        {0.0009996, "1 ms"},     {0.83, "830 ms"},         {0.9994, "999 ms"},
        {0.9996, "1.0 s"},       {3.14, "3.1 s"},          {9.94, "9.9 s"},
        {9.96, "10 s"},          {41.0, "41 s"},           {59.4, "59 s"},
        {59.96, "1 min 0 s"},    {72.0, "1 min 12 s"},     {3599.4, "59 min 59 s"},
        {3599.6, "1 h 00 min"},  {7500.0, "2 h 05 min"},   {86369.0, "23 h 59 min"},
        {86399.0, "1 d 0 h"},    {97200.0, "1 d 3 h"},     {-1.0, "\u2013"},
        {std::nan(""), "\u2013"}};
    for (const auto &[seconds, text] : cases) {
        check(aux_duration(seconds, true) == text, "the duration " + text);
    }
    // without UTF-8: "us" and "-"
    check(aux_duration(0.00042, false) == "420 us", "microseconds in ASCII");
    check(aux_duration(-1.0, false) == "-", "none in ASCII");
    // the record keeps the seconds as a number
    Message info{MessageKind::info, "example", "", "", "done in 1 min 12 s", {}, 72.0};
    check(info.json().find("\"time_s\":72}") != std::string::npos, "time_s in the JSON record");
}


#ifndef _WIN32
/// What `program --osc11` reports as the background of a terminal that answers the OSC 11 query
/// with `answer` ("" = silent): 1 for light, 0 for dark, -1 if it did not report. The query is
/// asked once per process, so the child runs on a pseudo terminal that this process plays.
int aux_background_on_pty(const char *program, const std::string &answer) {
    // 1. the pseudo terminal
    const int master = posix_openpt(O_RDWR | O_NOCTTY);
    if (master < 0 || grantpt(master) != 0 || unlockpt(master) != 0) {
        return -1;
    }
    const char *slave_name = ptsname(master);
    const pid_t child = slave_name != nullptr ? fork() : -1;
    if (child < 0) {
        return -1;
    }
    // 2. the child: the slave is its terminal, without the variables that decide the background
    if (child == 0) {
        setsid();
        const int slave = open(slave_name, O_RDWR);
        if (slave < 0) {
            _exit(127);
        }
        ioctl(slave, TIOCSCTTY, 0); // NOLINT(misc-include-cleaner): the header is <sys/ioctl.h>
        dup2(slave, STDIN_FILENO);
        dup2(slave, STDOUT_FILENO);
        dup2(slave, STDERR_FILENO);
        for (const char *name : {"CI", "COLORFGBG", "CORA_THEME", "NO_COLOR", "FORCE_COLOR"}) {
            unsetenv(name);
        }
        // 3. the program asks the question itself
        setenv("TERM", "xterm", 1);
        execl(program, program, "--osc11", static_cast<char *>(nullptr));
        _exit(127);
    }
    // the terminal: answer the query when it arrives, read the child's report
    std::string seen;
    bool answered = false;
    for (int round = 0; round < 200 && seen.find("light=") == std::string::npos; ++round) {
        pollfd in{master, POLLIN, 0};
        if (poll(&in, 1, 20) > 0) {
            std::array<char, 256> buffer{};
            const std::ptrdiff_t n = read(master, buffer.data(), buffer.size());
            if (n <= 0) {
                break;
            }
            seen.append(buffer.data(), static_cast<std::size_t>(n));
        }
        if (!answered && seen.find("\x1b]11;?") != std::string::npos) {
            answered = true;
            if (!answer.empty()) {
                const std::string reply = "\x1b]11;" + answer + "\x1b\\";
                if (write(master, reply.data(), reply.size()) < 0) {
                    break;
                }
            }
        }
    }
    // 5. the report of the child
    int status = 0;
    waitpid(child, &status, 0);
    close(master);
    const std::size_t at = seen.find("light=");
    return at == std::string::npos ? -1 : seen[at + 6] - '0';
}
#endif

/// A light background by the OSC 11 query of a terminal, asked of the terminal on stdin and stdout.
void background_by_query(const char *program) {
#ifdef _WIN32
    (void)program;
#else
    check(aux_background_on_pty(program, "rgb:ffff/ffff/ffff") == 1, "OSC 11: a white background");
    check(aux_background_on_pty(program, "rgb:ff/f0/e0") == 1, "OSC 11: two hex digits per part");
    check(aux_background_on_pty(program, "rgb:0000/0000/0000") == 0, "OSC 11: a black background");
    check(aux_background_on_pty(program, "rgb:12345/0/0") == 0, "OSC 11: too many digits is dark");
    check(aux_background_on_pty(program, "") == 0, "OSC 11: no answer is dark");
#endif
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // the child of background_by_query: the background the terminal on its stdin and stdout has
    if (argc > 1 && std::string(argv[1]) == "--osc11") {
        std::cout << "light=" << detect(true, "utf-8").light << "\n";
        return 0;
    }
    colour_only_on_a_terminal();
    unicode_and_background();
    the_colours();
    painting();
    the_blocks();
    the_output_format();
    the_streams();
    the_durations();
    background_by_query(argv[0]);
    return test::finish("terminal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
