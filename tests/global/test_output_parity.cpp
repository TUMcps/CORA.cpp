// test_output_parity - the blocks C++ prints, for tests/python/test_output_parity.py
//
// The error, warning, table, result, progress and display blocks in the plain style, which the
// Python test compares with Python's (the displays of a zonotope, a network of three paths with its
// graph, Mermaid and DOT, a nonlinear system, a polytope and trajectories); and the block of an
// uncaught error, printed by the terminate handler.

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has one language.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/message.h"
#include "cora/global/progress.h"
#include "cora/global/table.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <optional>
#include <source_location>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <stdio.h> // popen, pclose (POSIX)
#include <sys/resource.h>
#endif

using namespace cora;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

// The user's functions of the child that ends on an uncaught error, outside an anonymous namespace
// so that the symbol table names them.
namespace parity {

// kept as frames of their own (MSVC has no gnu:: attributes; there the frames are not shown)
#ifdef _MSC_VER
#define PARITY_NOINLINE __declspec(noinline)
#else
#define PARITY_NOINLINE [[gnu::noinline]]
#endif

PARITY_NOINLINE int level_two() {
    (void)plus(Zonotope(test::vec({0.0}), Tensor::eye(1)),
               Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2)));
    return 2;
}

PARITY_NOINLINE int level_one() { return level_two() + 1; }

} // namespace parity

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

/// A linear layer (out, in) of ones.
Linear aux_linear(int64_t out, int64_t in) {
    return {Tensor::ones({out, in}), Tensor::zeros({out})};
}

/// The network of three paths of #578 as its table, its graph, Mermaid and DOT.
std::string aux_network() {
    const NeuralNetwork net(
        {aux_linear(16, 4), ReLU(),
         Composite({{aux_linear(8, 16), ReLU()}, {aux_linear(4, 16)}, {}}, Aggregation::concat),
         aux_linear(2, 28)});
    const DisplayOptions options{20, 100};
    return display(net.record(), kPlain, options) + "\n" + graph(net.record(), kPlain, options) +
           "\n" + print(net, Format::mermaid) + print(net, Format::dot);
}

/// The van der Pol oscillator with an input, a polytope and five trajectories as their blocks.
std::string aux_others() {
    using Vars = std::vector<tensor::Expr>;
    const NonlinearSys vdp(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
    const Polytope P(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, -1.0}}), Tensor({1.0, 2.0, 0.5}));
    std::vector<double> v(40);
    for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = 0.5 * double(k);
    }
    const Trajectory traj(std::nullopt, Tensor::from_data(v, {5, 1, 4, 2}), std::nullopt,
                          {0.0, 0.1, 0.2, 0.3});
    return display(vdp.record(), kPlain) + "\n" + display(P.record(), kPlain) + "\n" +
           display(traj.record(), kPlain) + "\n";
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
std::string aux_uncaught(const char *program, const std::string &environment = "",
                         const char *mode = "--uncaught") {
#ifdef _WIN32
    (void)program;
    (void)environment;
    (void)mode;
    return "";
#else
    std::string out;
    FILE *child = popen(
        ("NO_COLOR=1 " + environment + " '" + std::string(program) + "' " + mode + " 2>&1").c_str(),
        "r");
    for (char buffer[256]; child != nullptr && std::fgets(buffer, sizeof buffer, child);) {
        out += buffer;
    }
    if (child != nullptr) {
        pclose(child);
    }
    return out;
#endif
}

/// The frames of the uncaught error of the child: the user's two functions and no library frame
/// (all with CORA_TRACEBACK=full), a list in JSON; without them the place of the call.
void aux_check_frames(const std::string &uncaught, const std::string &full, const std::string &json,
                      const std::string &thread) {
#ifdef _WIN32
    (void)uncaught;
    (void)full;
    (void)json;
    (void)thread;
#else
    if (uncaught.empty()) {
        return;
    }
    // the structure: an empty line, the frames, the corner on the last
    check(uncaught.find("│\n│ Traceback (most recent call last):\n") != std::string::npos,
          "the traceback after an empty line");
    check(uncaught.find("parity::level_two") != std::string::npos &&
              uncaught.find("parity::level_one") != std::string::npos,
          "the user's functions are named");
    check(uncaught.find("parity::level_one") < uncaught.find("parity::level_two"),
          "the outermost first");
    check(uncaught.find("╰   in parity::level_two") != std::string::npos, "the corner on the last");
    // no frame of the library
    const std::string frames = uncaught.substr(uncaught.find("Traceback"));
    check(frames.find("cora::") == std::string::npos, "no library frame");
    check(frames.find("libc") == std::string::npos && frames.find("std::") == std::string::npos,
          "no runtime frame");
    // CORA_TRACEBACK=full
    check(full.find("cora::") != std::string::npos &&
              full.find("parity::level_two") != std::string::npos,
          "the library's frames with CORA_TRACEBACK=full");
    // JSON
    check(json.find("\"frames\":[{") != std::string::npos &&
              json.find("\"function\":\"parity::level_two\"") != std::string::npos &&
              json.find("cora::") == std::string::npos,
          "the frames in JSON");
    // no frame of the user: no traceback
    check(thread.starts_with("CORA error (wrongValue):") &&
              thread.find("Traceback") == std::string::npos,
          "no traceback without a frame of the user (the place of the call, if there is one)");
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
                  << aux_display() << "=== network\n"
                  << aux_network() << "=== others\n"
                  << aux_others();
        return 0;
    }
    // an error raised on a thread that starts in the library: no frame of the user is left
    if (argc > 1 && std::string(argv[1]) == "--uncaught-thread") {
#ifndef _WIN32
        const rlimit none{0, 0};
        setrlimit(RLIMIT_CORE, &none);
        std::thread(&cora::detail::raise, Error::wrong_value, std::string("no user frame"),
                    std::source_location::current(), std::vector<std::string>{})
            .join();
#endif
    }
    // an error nobody catches: the terminate handler prints its block, without a core file
    if (argc > 1 && std::string(argv[1]) == "--uncaught") {
#ifndef _WIN32
        const rlimit none{0, 0};
        setrlimit(RLIMIT_CORE, &none);
#endif
        (void)parity::level_one();
    }
    // the C++ side alone: the header names the class, the place follows the text
    const std::string error = aux_error();
    check(error.starts_with("CORA error (dimensionMismatch):  cora::Error\n"), "the header");
    check(error.find("│ help: cora::help(\"ContSet.plus\")\n") != std::string::npos,
          "the help call");
    check(error.find("│\n") != std::string::npos && error.find("╰ ") != std::string::npos,
          "the frames or the place after an empty line");
    check(error.find("main") != std::string::npos || error.find("at ") != std::string::npos ||
              error.find(" in ") != std::string::npos,
          "the user's frame or the place");
    // the other blocks start with their headers
    check(aux_warning().starts_with("CORA warning (approximation):\n"), "the warning");
    check(aux_table().starts_with("CORA table (losses):\n"), "the table");
    check(aux_result().starts_with("CORA result (verified):\n"), "the result");
    check(aux_progress() == "CORA progress (demo): steps 10/10 \u00b7 5.0 s\n",
          "the progress line");
    check(aux_display().starts_with("Zonotope (dimension 2, 3 generators):\n"), "the display");
    check(aux_network().starts_with("NeuralNetwork (4 layers, 4 inputs, 2 outputs):\n"),
          "the network");
    check(aux_others().starts_with("NonlinearSys (2 states, 1 input, 2 outputs):\n"), "the others");
    // the uncaught error of a child program, with its frames
    const std::string uncaught = aux_uncaught(argv[0]);
    check(uncaught.empty() ||
              uncaught.starts_with("CORA error (dimensionMismatch):  cora::Error\n"),
          "the block of an uncaught error");
    aux_check_frames(uncaught, aux_uncaught(argv[0], "CORA_TRACEBACK=full"),
                     aux_uncaught(argv[0], "CORA_OUTPUT=json"),
                     aux_uncaught(argv[0], "", "--uncaught-thread"));
    return test::finish("output_parity");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
