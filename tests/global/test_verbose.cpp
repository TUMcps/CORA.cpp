// test_verbose - the switches of verbose output, their precedence, and the infos and results

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA switches its output with the option `verbose` of each function.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/message.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "testing.h"

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A public function that prints an info and a result, as an algorithm does.
struct Probe {
    static void run(std::optional<bool> call = {}) {
        const cora::detail::NamedCall named("Probe.run"); // a test's file names no function
        print_info("start", "the run starts", call);
        print_result(ResultVerdict::verified, "the property holds", call);
    }
};

/// Each scope, from everything to one kind of one function, and the order in which they win.
void the_switches_and_their_precedence() {
    reset_verbose();
    check(verbose(Output::info, "LinearSys.reach"), "on without any setting");
    set_verbose(false);
    check(!verbose(Output::info, "LinearSys.reach"), "everything off");
    set_verbose(Output::info, true);
    check(verbose(Output::info, "LinearSys.reach") && !verbose(Output::table, "LinearSys.reach"),
          "a kind beats everything");
    // a function beats a kind; a kind of a function, then the call, beat it
    set_verbose("LinearSys.reach", false);
    check(!verbose(Output::info, "LinearSys.reach") && verbose(Output::info, "Zonotope.plus"),
          "a function beats a kind");
    set_verbose("LinearSys.reach", Output::info, true);
    check(verbose(Output::info, "LinearSys.reach") && !verbose(Output::result, "LinearSys.reach"),
          "a kind of a function beats the function");
    check(!verbose(Output::info, "LinearSys.reach", false) &&
              verbose(Output::table, "LinearSys.reach", true),
          "the call's own setting beats all");
    reset_verbose();
    check(verbose(Output::table, "LinearSys.reach"), "reset_verbose forgets everything");
    check(std::string(output_name(Output::banner)) == "banner" &&
              std::string(verdict_name(ResultVerdict::falsified)) == "falsified",
          "the names of kinds and verdicts");
}

/// A scope sets one switch and restores what was there before.
void scopes_restore() {
    reset_verbose();
    {
        const VerboseScope quiet(false);
        check(!verbose(Output::info), "off in the scope");
        {
            const VerboseScope loud(Output::info, true);
            check(verbose(Output::info) && !verbose(Output::table), "a kind in a nested scope");
        }
        check(!verbose(Output::info), "the kind restored");
        const VerboseScope one("LinearSys.reach", true);
        const VerboseScope kind("LinearSys.reach", Output::progress, false);
        check(verbose(Output::info, "LinearSys.reach") &&
                  !verbose(Output::progress, "LinearSys.reach"),
              "a function and a kind of it in scopes");
    }
    check(verbose(Output::info) && verbose(Output::progress, "LinearSys.reach"),
          "everything restored after the scopes");
}

/// Infos and results reach the handler with their kind and the name of the active call.
void infos_and_results_name_the_call() {
    reset_verbose();
    std::vector<std::pair<Message, Output>> got;
    InfoHandler previous =
        set_info_handler([&got](const Message &m, Output kind) { got.emplace_back(m, kind); });
    Probe::run();
    check(got.size() == 2 && got[0].first.kind == MessageKind::info && got[0].first.id == "start" &&
              got[0].first.call == "Probe.run" && got[0].second == Output::info,
          "an info with its call");
    check(got.size() == 2 && got[1].first.kind == MessageKind::result &&
              got[1].first.id == "verified" && got[1].second == Output::result,
          "a result with its verdict");
    got.clear();
    // the switch of the function and the call's own
    set_verbose("Probe.run", false);
    Probe::run();
    check(got.empty(), "the function switched off");
    Probe::run(true);
    check(got.size() == 2, "the call switched on beats the function");
    reset_verbose();
    set_info_handler({});
    Probe::run();
    set_info_handler(std::move(previous));
    check(got.size() == 2, "an empty handler silences them");
}

/// The default handler prints the block on stdout, or a JSON line.
void the_default_handler_prints() {
    reset_verbose();
    std::string out;
    terminal::set_writer(
        terminal::Stream::out, [&out](std::string_view text) { out += text; },
        [] { return terminal::Style{0, true, false}; });
    print_info("example", "example_a.cpp");
    check(out == "CORA info (example):\n╰ example_a.cpp\n", "the block of an info");
    out.clear();
    set_output(OutputFormat::json);
    print_result(ResultVerdict::unknown, "open");
    set_output(OutputFormat::text);
    check(out.starts_with(R"({"kind":"result","id":"unknown")"), "a result as a JSON line");
    out.clear();
    print_info("example", "hidden", false, Output::banner);
    check(out.empty(), "a banner switched off by its call");
    terminal::set_writer(terminal::Stream::out, {}, {});
}

/// CORA_VERBOSE is the default under every setting: "0", kinds, functions and function:kind.
void the_environment_is_the_default() {
    // the environment is read once, at the first lookup: this test runs first
    test::set_env("CORA_VERBOSE", "1,banner=0,Env.run=0,Other.run:info=0,progress=on");
    check(!verbose(Output::banner) && verbose(Output::info) && verbose(Output::progress),
          "a kind of the environment");
    check(!verbose(Output::info, "Env.run") && !verbose(Output::info, "Other.run") &&
              verbose(Output::result, "Other.run"),
          "a function and a kind of a function of the environment");
    set_verbose(Output::banner, true);
    check(verbose(Output::banner), "a setting beats the environment");
    reset_verbose();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_environment_is_the_default();
    the_switches_and_their_precedence();
    scopes_restore();
    infos_and_results_name_the_call();
    the_default_handler_prints();
    return test::finish("verbose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
