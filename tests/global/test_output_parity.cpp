// test_output_parity - the blocks C++ prints, for tests/python/test_output_parity.py
//
// The error, warning, table, result, progress and display blocks in the plain style, which the
// Python test compares with Python's; and the block of an uncaught error, printed by the terminate
// handler.

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has one language.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/progress.h"
#include "cora/global/table.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

#ifndef _WIN32
#include <stdio.h> // popen, pclose (POSIX)
#include <sys/resource.h>
#endif

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The style of the comparison: no colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The error of a sum of sets of different dimensions, as an uncaught error prints it.
std::string aux_error() {
    try {
        (void)plus(Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2)),
                   Zonotope(test::vec({0.0, 0.0, 0.0}), Tensor::eye(3)));
    } catch (const Error &e) {
        return terminal::uncaught(e, kPlain);
    }
    return "";
}

/// The warning of an interval as the subtrahend of mink_diff, as its block.
std::string aux_warning() {
    std::string out;
    const WarningHandler previous = set_warning_handler(
        [&out](const Message &warning) { out = terminal::render(warning, kPlain); });
    (void)Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2) * 2.0)
        .mink_diff(Interval(test::vec({-0.5, -0.5}), test::vec({0.5, 0.5})));
    set_warning_handler(previous);
    return out;
}

/// A table of two rows and a summary, as its text.
std::string aux_table() {
    std::ostringstream sink;
    Table t("losses", {"epoch", "loss"}, {"i", ".2f"}, {.design = "cora", .out = &sink});
    t.print_header();
    t.print_row({std::int64_t{1}, 0.5});
    t.print_row({std::int64_t{2}, 0.25});
    t.print_footer("done");
    return t.text(kPlain);
}

/// A zonotope as its block and its JSON object.
std::string aux_display() {
    const Zonotope Z(test::vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}));
    return display(Z.record(), kPlain) + "\n" + to_json(Z) + "\n";
}

/// A verified result, as print_result writes it.
std::string aux_result() {
    std::string out;
    terminal::set_writer(
        terminal::Stream::out, [&out](std::string_view text) { out += text; },
        [] { return kPlain; });
    print_result(ResultVerdict::verified, "the property holds");
    terminal::set_writer(terminal::Stream::out, {}, {});
    return out;
}

/// A loop of ten steps of half a second on the clock of the test: its final line, plain.
std::string aux_progress() {
    std::string out;
    std::atomic<double> now{0.0};
    cora::detail::set_progress_clock([&now] { return now.load(); });
    terminal::set_writer(
        terminal::Stream::err, [&out](std::string_view text) { out += text; },
        [] { return kPlain; });
    for (const std::size_t k : progress(10, "steps", {.name = "demo"})) {
        (void)k;
        now = now + 0.5;
    }
    terminal::set_writer(terminal::Stream::err, {}, {});
    cora::detail::set_progress_clock({});
    return out;
}

/// What this program prints when it ends on an uncaught error (run again with --uncaught, without
/// colour); "" where that cannot be run (Windows).
std::string aux_uncaught(const char *program) {
#ifdef _WIN32
    (void)program;
    return "";
#else
    std::string out;
    FILE *child = popen(("NO_COLOR=1 '" + std::string(program) + "' --uncaught 2>&1").c_str(), "r");
    for (char buffer[256]; child != nullptr && std::fgets(buffer, sizeof buffer, child);) {
        out += buffer;
    }
    if (child != nullptr) {
        pclose(child);
    }
    return out;
#endif
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // the blocks, each after a line of its name, for the test of Python
    if (argc > 1 && std::string(argv[1]) == "--print") {
        std::cout << "=== error\n"
                  << aux_error() << "=== warning\n"
                  << aux_warning() << "=== table\n"
                  << aux_table() << "=== result\n"
                  << aux_result() << "=== progress\n"
                  << aux_progress() << "=== display\n"
                  << aux_display();
        return 0;
    }
    // an error nobody catches: the terminate handler prints its block, without a core file
    if (argc > 1 && std::string(argv[1]) == "--uncaught") {
#ifndef _WIN32
        const rlimit none{0, 0};
        setrlimit(RLIMIT_CORE, &none);
#endif
        (void)plus(Zonotope(test::vec({0.0}), Tensor::eye(1)),
                   Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2)));
    }
    // the C++ side alone: the header names the class, the place follows the text
    const std::string error = aux_error();
    check(error.starts_with("CORA error (dimensionMismatch):  cora::Error\n"), "the header");
    check(error.find("│ help: cora::help(\"ContSet.plus\")\n") != std::string::npos,
          "the help call");
    check(error.find("│\n╰ at ") != std::string::npos, "the place after an empty line");
    check(aux_warning().starts_with("CORA warning (approximation):\n"), "the warning");
    check(aux_table().starts_with("CORA table (losses):\n"), "the table");
    check(aux_result().starts_with("CORA result (verified):\n"), "the result");
    check(aux_progress() == "CORA progress (demo): steps 10/10 \u00b7 5.0 s\n",
          "the progress line");
    check(aux_display().starts_with("Zonotope (dimension 2, 3 generators):\n"), "the display");
    const std::string uncaught = aux_uncaught(argv[0]);
    check(uncaught.empty() ||
              uncaught.starts_with("CORA error (dimensionMismatch):  cora::Error\n"),
          "the block of an uncaught error");
    return test::finish("output_parity");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
