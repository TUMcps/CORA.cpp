// test_progress - the progress line: when it shows, its nesting, its switches, its output
//
// The clock and the writer are replaced, so that a run of minutes takes no time: each test sets the
// clock to the moment of each step.

// Authors:       Claude Sonnet 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no progress bar.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/progress.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "testing.h"

#include <atomic>
#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace cora;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The moment of the fake clock, and what the fake terminal received.
std::atomic<double> now{0.0};
std::string out;

/// A check that shows what the terminal received if it fails.
void check(bool ok, const std::string &what) {
    test::check(ok, what);
    if (!ok) {
        std::cerr << "--- received:\n"
                  << out.substr(out.size() > 700 ? out.size() - 700 : 0) << "---\n";
    }
}

/// How often `part` occurs in `text`.
std::size_t aux_count(const std::string &text, const std::string &part) {
    std::size_t n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) {
        ++n;
    }
    return n;
}

/// Whether `text` contains `part`.
bool aux_has(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}

/// The fake clock and a terminal (or a file) that writes into `out`.
void aux_setup(bool tty, bool json = false) {
    test::unset_env("CORA_PROGRESS_DEPTH");
    test::unset_env("CORA_PROGRESS_INTERVAL");
    test::unset_env("CORA_OUTPUT");
    reset_verbose();
    now = 0.0;
    out.clear();
    cora::detail::set_progress_clock([] { return now.load(); },
                                     cora::detail::ProgressTiming{1.0, 0.1, 10.0});
    // the progress line goes to standard error; both streams of the fake terminal share `out`
    for (const terminal::Stream stream : {terminal::Stream::out, terminal::Stream::err}) {
        terminal::set_writer(
            stream, [](std::string_view text) { out += text; },
            [tty] { return terminal::Style{0, true, false, tty}; });
    }
    set_output(json ? OutputFormat::json : OutputFormat::text);
}

/// The real clock and stdout again.
void aux_teardown() {
    cora::detail::set_progress_clock({});
    terminal::set_writer(terminal::Stream::out, {}, {});
    terminal::set_writer(terminal::Stream::err, {}, {});
    set_output(OutputFormat::text);
    reset_verbose();
    test::unset_env("CORA_PROGRESS_DEPTH");
}

/// A loop of `n` steps of `dt` seconds each.
void aux_run(std::size_t n, double dt, const std::string &unit = "steps",
             const ProgressOptions &options = {.name = "demo"}) {
    for (const std::size_t k : progress(n, unit, options)) {
        (void)k;
        now = now + dt;
    }
}

/// Fewer than a second prints nothing, on a terminal and elsewhere.
void short_runs_print_nothing() {
    for (const bool tty : {true, false}) {
        aux_setup(tty);
        aux_run(10, 0.05);
        check(out.empty(), "a run of half a second prints nothing");
        aux_run(100, 0.02);
        check(out.empty() == false, "a run of two seconds prints its final line");
        aux_teardown();
    }
}

/// Without a terminal: a plain line every 10 s, the final line, no bar, no escape sequence.
void plain_lines_when_no_terminal() {
    aux_setup(false);
    aux_run(100, 0.5);
    check(aux_count(out, "\n") == 6, "five periodic lines and the final one");
    check(out.starts_with("CORA progress (demo): steps 20/100 · 10 s · ETA 40 s\n"),
          "the first plain line after 10 s");
    check(out.ends_with("CORA progress (demo): steps 100/100 · 50 s\n"),
          "the final line has the count and the time, no estimate");
    check(!aux_has(out, "\x1b") && !aux_has(out, "█"), "no escape sequence and no bar");
    aux_teardown();
}

/// On a terminal: the line is redrawn in place at most ten times a second, then replaced.
void a_terminal_redraws_in_place() {
    aux_setup(true);
    aux_run(200, 0.01);
    const std::size_t frames = aux_count(out, "CORA progress (demo):");
    check(frames >= 8 && frames <= 13, "about ten frames in the second after the first");
    check(aux_has(out, "\x1b[2A\r\x1b[J"), "the cursor moves up over the old block");
    check(aux_has(out, "█") && aux_has(out, "ETA "), "a bar and an estimate while running");
    check(out.ends_with("CORA progress (demo):\n╰ steps ██████"
                        "████████████"
                        "██  200/200 · 2.0 s\n"),
          "the final line replaces the block");
    aux_teardown();
}

/// A loop inside a loop is a level under it: labels in one column, inner lines gone at the end.
void nested_loops_are_levels() {
    aux_setup(true);
    for (const std::size_t i : progress(4, "instances", {.name = "demo"})) {
        (void)i;
        for (const std::size_t j : progress(20, "regions")) {
            (void)j;
            now = now + 0.1;
        }
    }
    check(aux_has(out, "│ instances █") && aux_has(out, "╰ regions   "),
          "two levels, the labels in one column");
    check(out.ends_with("CORA progress (demo):\n╰ instances "
                        "████████████"
                        "████████  4/4 · 8.0 s\n"),
          "only the outermost line stays");
    aux_teardown();
}

/// `keep` leaves the final line of an inner level above the block, plain or on a terminal.
void keep_leaves_the_final_line() {
    for (const bool tty : {true, false}) {
        aux_setup(tty);
        for (const std::size_t i : progress(3, "instances", {.name = "demo"})) {
            (void)i;
            aux_run(8, 0.125, "regions", {.keep = true});
        }
        check(aux_count(out, "instances > regions 8/8 \u00b7 1.0 s") == 3,
              "the final line of each kept level, once a second has passed");
        aux_teardown();
    }
}

/// At most CORA_PROGRESS_DEPTH levels are drawn; deeper ones count.
void the_depth_is_limited() {
    aux_setup(true);
    test::set_env("CORA_PROGRESS_DEPTH", "2");
    std::size_t deepest = 0;
    for (const std::size_t i : progress(2, "outer", {.name = "demo"})) {
        (void)i;
        for (const std::size_t j : progress(2, "middle")) {
            (void)j;
            Progress inner(5, "inner");
            for (int k = 0; k < 5; ++k) {
                now = now + 0.5;
                inner.step();
            }
            deepest += inner.count();
        }
    }
    check(deepest == 20, "a level that is not drawn still counts");
    check(aux_has(out, "middle") && !aux_has(out, "inner"), "two levels are drawn, not the third");
    aux_teardown();
}

/// Parallel siblings each get a line up to the limit, then they are one line with their sum.
void parallel_siblings_are_summed() {
    for (const int threads : {2, 5}) {
        aux_setup(true);
        // the loop of the starting thread, and a loop in each thread that it starts
        {
            const Progress outer(1, "instances", {.name = "demo"});
            std::atomic<int> ready{0};
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(threads));
            // each thread makes its loop, waits for the others, then counts at the second
            for (int t = 0; t < threads; ++t) {
                pool.emplace_back([&] {
                    Progress inner(10, "regions");
                    ++ready;
                    while (ready < threads) {
                        std::this_thread::yield();
                    }
                    now = 2.0;
                    for (int k = 0; k < 10; ++k) {
                        inner.step();
                    }
                });
            }
            for (std::thread &t : pool) {
                t.join();
            }
        }
        if (threads == 2) {
            check(aux_has(out, "\u2502 instances") && aux_has(out, "regions"),
                  "a line per thread under the parent");
            check(!aux_has(out, "threads)"), "few siblings are not summed");
        } else {
            check(aux_has(out, "regions (5 threads)"), "many siblings are one line");
        }
        aux_teardown();
    }
}

/// The switches: everything, a kind, a function's kind, and the call's own.
void the_switches_apply() {
    // the kind of verbose output, off
    aux_setup(false);
    set_verbose(Output::progress, false);
    aux_run(100, 0.5);
    check(out.empty(), "the kind switched off");
    reset_verbose();
    aux_run(100, 0.5, "steps", {.verbose = false, .name = "demo"});
    check(out.empty(), "the call's own switch");
    {
        const cora::detail::NamedCall named("Probe.run");
        set_verbose("Probe.run", Output::progress, false);
        aux_run(100, 0.5, "steps", {});
        check(out.empty(), "a kind of a function");
        reset_verbose();
        aux_run(100, 0.5, "steps", {});
        check(out.ends_with("CORA progress (Probe.run): steps 100/100 · 50 s\n"),
              "the header names the call the user made");
    }
    Progress off(3, "steps", {.verbose = false});
    off.step(2);
    check(off.count() == 2 && off.total() == 3 && off.unit() == "steps", "an off loop counts");
    aux_teardown();
}

/// Under CORA_OUTPUT=json every level writes a record with its path.
void json_records() {
    aux_setup(true, true);
    for (const std::size_t i : progress(2, "instances", {.name = "demo"})) {
        (void)i;
        aux_run(40, 0.5, "regions");
    }
    check(aux_has(out, R"("kind":"progress","call":"demo","path":["instances","regions"],)"),
          "a record with the path of the level");
    check(aux_has(out, R"("count":20,"total":40,"elapsed_s":10,"eta_s":10,"done":false})"),
          "the count, the total and the times");
    check(aux_has(out, R"("path":["instances"],"unit":"instances","count":2,"total":2,)") &&
              aux_has(out, R"("done":true})"),
          "the final record");
    check(!aux_has(out, "\x1b"), "no escape sequence");
    aux_teardown();
}

/// A message printed while the block is shown clears it, prints, and draws it again.
void a_message_in_between() {
    aux_setup(true);
    std::size_t before = 0;
    for (const std::size_t k : progress(40, "steps", {.name = "demo"})) {
        now = now + 0.1;
        if (k == 20) {
            before = out.size();
            print_info("example", "hello there");
        }
    }
    const std::string between = out.substr(before);
    const std::size_t erase = between.find("\x1b[2A\r\x1b[J");
    const std::size_t message = between.find("CORA info (example):");
    const std::size_t again = between.find("CORA progress (demo):", message);
    check(erase == 0 && message > erase && again > message,
          "the block is cleared, the message printed, the block drawn again");
    aux_teardown();
}

/// A loop ended on another thread than the one that made it leaves nothing dangling behind.
void a_loop_ended_on_another_thread() {
    aux_setup(false);
    // a loop made here, finished and destroyed on another thread
    auto first = std::make_unique<Progress>(5, "steps", ProgressOptions{.name = "first"});
    std::thread other([&first] {
        first->finish();
        first.reset();
    });
    other.join();
    // an outer loop finished elsewhere before the inner one that was made under it
    auto outer = std::make_unique<Progress>(1, "outer", ProgressOptions{.name = "outer"});
    auto inner = std::make_unique<Progress>(1, "inner");
    std::thread ender([&outer] { outer.reset(); });
    ender.join();
    inner.reset();
    // the first thread starts a loop again: an outermost one, with its own header
    out.clear();
    now = 0.0;
    {
        Progress third(2, "steps", {.name = "third"});
        third.step(2);
        now = 3.0;
    }
    check(out == "CORA progress (third): steps 2/2 \u00b7 3.0 s\n", "a new loop after the others");
    aux_teardown();
}

/// Without a known length: the count and the time; a break ends the line at the count reached.
void unknown_length_and_early_break() {
    aux_setup(false);
    for (const std::size_t k : progress(std::nullopt, "iterations", {.name = "demo"})) {
        now = now + 0.5;
        if (k == 6) {
            break;
        }
    }
    check(out == "CORA progress (demo): iterations 6 · 3.5 s\n",
          "the count reached, no bar, no estimate");
    aux_teardown();
}

/// A range over a container, and counting by hand.
void containers_and_manual_counts() {
    // the elements of a container
    aux_setup(false);
    const std::vector<int> regions = {3, 1, 4, 1, 5};
    int sum = 0;
    for (const int r : progress(regions, "regions", {.name = "demo"})) {
        sum += r;
        now = now + 1.0;
    }
    check(sum == 14 && out == "CORA progress (demo): regions 5/5 · 5.0 s\n",
          "the elements of a container");
    out.clear();
    now = 0.0;
    {
        Progress p(100, "steps", {.name = "demo"});
        p.step(30);
        now = 4.0;
        p.step(20);
        check(p.count() == 50, "a count of several steps at once");
        p.finish();
        p.finish();
    }
    check(out == "CORA progress (demo): steps 50/100 · 4.0 s\n", "finish ends it once");
    aux_teardown();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    short_runs_print_nothing();
    plain_lines_when_no_terminal();
    a_terminal_redraws_in_place();
    nested_loops_are_levels();
    keep_leaves_the_final_line();
    the_depth_is_limited();
    parallel_siblings_are_summed();
    the_switches_apply();
    json_records();
    a_message_in_between();
    a_loop_ended_on_another_thread();
    unknown_length_and_early_break();
    containers_and_manual_counts();
    return test::finish("progress");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
