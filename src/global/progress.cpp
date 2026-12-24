// progress - the tree of running loops, and how their progress is drawn, written or recorded
//
// Every loop that counts is a node of a tree: a node made while another is running on the same
// thread hangs under it, a node made on a thread that runs none (a worker of a parallel loop)
// hangs under the newest loop of another thread. One lock guards the tree and the display; the
// steps themselves only count (progress.h). On a terminal the display is the header and one line
// per level, redrawn in place; elsewhere the outermost loop writes a plain line, in JSON every
// level writes a record.
//
// Syntax:
//           Progress p(n, "regions");
//           p.step();
//
// See also: cora/global/progress.h, cora/global/terminal.h, cora/global/verbose.h

// Authors:       Claude Sonnet 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no progress bar.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/progress.h"
#include "cora/global/message.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "global/call_name.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/ioctl.h> // IWYU pragma: keep  (TIOCGWINSZ)
#include <unistd.h>
#endif

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The tree of loops -------------------------------------------------------------------------------

/// A loop that counts: where it stands in the tree, and what its lines show.
struct Node {
    const std::atomic<std::size_t> *count = nullptr;
    std::optional<std::size_t> total;
    std::string unit;
    mutable std::string header;          ///< the name of the header (of an outermost loop)
    mutable bool named = false;          ///< whether `header` is known yet
    std::string given, fallback;         ///< the names the options give
    const detail::Call *frame = nullptr; ///< the calls it was made in, named when first shown
    bool keep = false;
    bool adopted = false;  ///< made on a thread that ran no loop, under a loop of another thread
    bool detached = false; ///< its parent ended first: it counts, and shows nothing
    int depth = 0;
    double start = 0;
    Node *parent = nullptr;
    Node *previous = nullptr; ///< the loop that was running on its thread before it
    std::vector<Node *> children;
    std::thread::id owner;
};

/// A line of the display: the loop's state as shown, or the sum of parallel siblings.
struct Line {
    std::vector<std::string> path;
    std::string label;
    std::size_t count = 0;
    std::optional<std::size_t> total;
    double elapsed = 0;
    bool done = false;
};

/// The seconds of the steady clock.
double aux_steady() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// The value of an environment variable as a number, `fallback` if it is unset or not a number.
double aux_env_number(const char *name, double fallback) {
    const char *raw = std::getenv(name); // NOLINT(concurrency-mt-unsafe): read, never set here
    char *end = nullptr;
    const double value = raw == nullptr ? 0.0 : std::strtod(raw, &end);
    return raw != nullptr && end != raw && value >= 0 ? value : fallback;
}

/// The display and its tree, one for the process; made once and never destroyed, so that a loop
/// that ends during the exit of the program still finds it.
struct Manager {
    std::mutex mutex;
    std::vector<Node *> live; ///< every loop shown, oldest first
    std::function<double()> clock;
    std::optional<detail::ProgressTiming> timing;
    std::atomic<bool> block_shown{false};
    std::atomic<int> dirty{
        0}; ///< text went unprotected over the block: 1, without its line break: 2
    std::map<std::thread::id, Node *> current; ///< the loop running on each thread
    int drawn_lines = 0; ///< the lines of the block on the terminal, header included
    Node *cadence_root = nullptr;
    double last_draw = 0;
    double last_plain = 0;
    std::vector<Line> pending; ///< the final lines of `keep` levels before the first output

    /// The seconds of the clock.
    double now() const { return clock ? clock() : aux_steady(); }

    /// The moments of the display.
    detail::ProgressTiming times() const {
        if (timing) {
            return *timing;
        }
        detail::ProgressTiming t;
        t.plain = aux_env_number("CORA_PROGRESS_INTERVAL", t.plain);
        return t;
    }
};

Manager &aux_manager() {
    static Manager *manager = new Manager; // NOLINT(cppcoreguidelines-owning-memory): never freed
    return *manager;
}

/// The outermost loop that is shown, the oldest one.
Node *aux_display_root(Manager &m) {
    for (Node *n : m.live) {
        if (n->parent == nullptr && !n->detached) {
            return n;
        }
    }
    return nullptr;
}

/// The outermost loop above a node.
const Node *aux_root_of(const Node *n) {
    while (n->parent != nullptr) {
        n = n->parent;
    }
    return n;
}

/// The path of units from the outermost loop to a node.
std::vector<std::string> aux_path(const Node &n) {
    std::vector<std::string> path;
    for (const Node *at = &n; at != nullptr; at = at->parent) {
        path.insert(path.begin(), at->unit);
    }
    return path;
}


// The environment ---------------------------------------------------------------------------------

/// How many levels are drawn: CORA_PROGRESS_DEPTH, default 3.
int aux_depth_limit() {
    return std::max(1, static_cast<int>(aux_env_number("CORA_PROGRESS_DEPTH", 3)));
}

/// The name of the running program, "" if the system does not tell.
std::string aux_program() {
#ifdef __linux__
    std::string name;
    std::ifstream in("/proc/self/comm");
    std::getline(in, name);
    return name;
#else
    return "";
#endif
}

/// The width of the terminal in columns, 80 if unknown.
int aux_width() {
#ifndef _WIN32
    winsize size{};
    // NOLINTNEXTLINE(misc-include-cleaner): TIOCGWINSZ is sys/ioctl.h's
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col > 0) {
        return size.ws_col;
    }
#endif
    return static_cast<int>(aux_env_number("COLUMNS", 80));
}

/// The characters of a text (its UTF-8 sequences, not its bytes).
std::size_t aux_length(std::string_view text) {
    const auto first = [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; };
    return static_cast<std::size_t>(std::count_if(text.begin(), text.end(), first));
}

/// The header name of an outermost loop: the given one, the call's, the fallback, the program's.
std::string aux_header(const std::string &given, const std::string &call,
                       const std::string &fallback) {
    for (const std::string &name : {given, call, fallback}) {
        if (!name.empty()) {
            return name;
        }
    }
    const std::string program = aux_program();
    return program.empty() ? "program" : program;
}


/// The header name of a loop, looked up when it is first needed: the call's name costs a walk
/// over the calls, which a loop that never shows does not pay (its calls still run when it shows).
const std::string &aux_name(const Node &n) {
    if (!n.named) {
        const std::string call =
            n.given.empty() && n.frame != nullptr ? detail::call_names_from(n.frame).call : "";
        n.header = aux_header(n.given, call, n.fallback);
        n.named = true;
    }
    return n.header;
}


// The lines ---------------------------------------------------------------------------------------

/// The line of a node at a moment.
Line aux_line(const Node &n, double now, bool done) {
    Line line;
    line.path = aux_path(n);
    line.label = n.unit;
    line.count = n.count->load(std::memory_order_relaxed);
    line.total = n.total;
    line.elapsed = std::max(0.0, now - n.start);
    line.done = done;
    return line;
}

/// The line that sums parallel siblings of one unit: their counts and totals, the longest time.
Line aux_sum(const std::vector<const Node *> &group, double now) {
    Line sum = aux_line(*group.front(), now, false);
    sum.label = group.front()->unit + " (" + std::to_string(group.size()) + " threads)";
    sum.count = 0;
    sum.total = 0;
    for (const Node *c : group) {
        sum.count += c->count->load(std::memory_order_relaxed);
        sum.total = c->total && sum.total ? std::optional<std::size_t>(*sum.total + *c->total)
                                          : std::nullopt;
        sum.elapsed = std::max(sum.elapsed, now - c->start);
    }
    return sum;
}

/// The lines of a loop and what runs under it, down to the depth limit; parallel siblings of one
/// unit beyond the limit are one line.
void aux_walk(const Node &n, double now, int limit, std::vector<Line> &out) {
    // the loop itself, if its level is drawn
    if (n.depth >= limit) {
        return;
    }
    out.push_back(aux_line(n, now, false));
    // the loops one after another, then the parallel ones by unit
    std::vector<const Node *> adopted;
    std::vector<std::string> units;
    for (const Node *c : n.children) {
        if (!c->adopted) {
            aux_walk(*c, now, limit, out);
        } else {
            adopted.push_back(c);
            if (std::find(units.begin(), units.end(), c->unit) == units.end()) {
                units.push_back(c->unit);
            }
        }
    }
    for (const std::string &unit : units) {
        std::vector<const Node *> group;
        std::copy_if(adopted.begin(), adopted.end(), std::back_inserter(group),
                     [&](const Node *c) { return c->unit == unit; });
        // few of them, or no room below: a line each; many: one line with the sum
        if (static_cast<int>(group.size()) <= limit || n.depth + 1 >= limit) {
            for (const Node *c : group) {
                aux_walk(*c, now, limit, out);
            }
        } else {
            out.push_back(aux_sum(group, now));
        }
    }
}

/// The time left, from the pace so far; none if it is not known or the loop is done.
std::optional<double> aux_eta(const Line &line) {
    if (!line.total || line.done || line.count <= 0 || line.count >= *line.total) {
        return std::nullopt;
    }
    return line.elapsed * static_cast<double>(*line.total - line.count) /
           static_cast<double>(line.count);
}


// The texts ---------------------------------------------------------------------------------------

/// The count of a line as text: "412/1000" padded to the widths, or "57".
std::string aux_count(const Line &line, std::size_t numerator, std::size_t denominator) {
    std::string done = std::to_string(line.count);
    if (!line.total) {
        return done;
    }
    std::string all = std::to_string(*line.total);
    done.insert(0, numerator > done.size() ? numerator - done.size() : 0, ' ');
    all.append(denominator > all.size() ? denominator - all.size() : 0, ' ');
    return done + "/" + all;
}

/// The bar of a fraction in `cells` cells: the full part in the colour of the reach sets, the rest
/// muted.
std::string aux_bar(double fraction, int cells, const terminal::Style &style) {
    const int full = static_cast<int>(std::floor(std::clamp(fraction, 0.0, 1.0) * cells));
    const std::string on = style.unicode ? "█" : "#";
    const std::string off = style.unicode ? "░" : "-";
    std::string filled, rest;
    for (int i = 0; i < cells; ++i) {
        (i < full ? filled : rest) += i < full ? on : off;
    }
    return terminal::paint(filled, terminal::Role::code, style) +
           terminal::paint(rest, terminal::Role::muted, style);
}

/// The time part of a line: " · 41 s · ETA 1 min 8 s".
std::string aux_times(const Line &line, const terminal::Style &style) {
    const std::string dot = style.unicode ? " · " : " - ";
    std::string out = dot + format_duration(line.elapsed);
    if (const std::optional<double> eta = aux_eta(line)) {
        out += dot + "ETA " + format_duration(*eta);
    }
    return out;
}

/// The widths of the columns of the lines of a block: label, numerator, denominator of the count.
struct Columns {
    std::size_t label = 0, numerator = 0, denominator = 0;
    bool any_bar = false;
};

Columns aux_columns(const std::vector<Line> &lines) {
    Columns c;
    for (const Line &l : lines) {
        c.label = std::max(c.label, aux_length(l.label));
        c.numerator = std::max(c.numerator, std::to_string(l.count).size());
        c.any_bar = c.any_bar || l.total.has_value();
        if (l.total) {
            c.denominator = std::max(c.denominator, std::to_string(*l.total).size());
        }
    }
    return c;
}

/// The cells of the bars: 20, fewer where the terminal is narrow, none below 6.
int aux_bar_cells(const std::vector<Line> &lines, const Columns &c, const terminal::Style &style,
                  int width) {
    std::size_t longest = 0;
    for (const Line &l : lines) {
        const std::size_t count = aux_length(aux_count(l, c.numerator, c.denominator));
        longest = std::max(longest, c.label + 2 + count + aux_length(aux_times(l, style)) + 2);
    }
    const int room = width - static_cast<int>(longest) - 3;
    return !c.any_bar || room < 6 ? 0 : std::min(20, room);
}

/// The lines of a block: the unit labels in one column, the bars, the counts and the times.
std::vector<std::string> aux_texts(const std::vector<Line> &lines, const terminal::Style &style,
                                   int width) {
    const Columns c = aux_columns(lines);
    const int cells = aux_bar_cells(lines, c, style, width);
    std::vector<std::string> texts;
    for (const Line &l : lines) {
        std::string text = l.label + std::string(c.label - aux_length(l.label), ' ') + " ";
        if (cells > 0) {
            const double fraction =
                l.total ? static_cast<double>(l.count) /
                              static_cast<double>(std::max<std::size_t>(*l.total, 1))
                        : 0.0;
            text += (l.total ? aux_bar(fraction, cells, style)
                             : std::string(static_cast<std::size_t>(cells), ' ')) +
                    " ";
        }
        texts.push_back(text + " " + aux_count(l, c.numerator, c.denominator) +
                        aux_times(l, style));
    }
    return texts;
}

/// The path of a line as "instances > regions".
std::string aux_path_text(const Line &line) {
    std::string out;
    for (const std::string &part : line.path) {
        out += (out.empty() ? "" : " > ") + part;
    }
    return out;
}

/// "CORA progress (<name>)", the header without its colon.
std::string aux_head(const std::string &name) { return "CORA progress (" + name + ")"; }

/// A line on its own, for a plain log: the header and the path, count and times.
std::string aux_plain(const std::string &name, const Line &line, const terminal::Style &style) {
    std::string count = std::to_string(line.count);
    count += line.total ? "/" + std::to_string(*line.total) : "";
    return terminal::paint(aux_head(name) + ":", terminal::Role::info, style) + " " +
           aux_path_text(line) + " " + count + aux_times(line, style) + "\n";
}

/// A number as JSON, "null" if it is none.
std::string aux_json_number(std::optional<double> value) {
    if (!value) {
        return "null";
    }
    char text[40];
    std::snprintf(text, sizeof text, "%.17g", *value);
    return text;
}

/// The record of a line: its call, the path of units, count, total, times and whether it is done.
std::string aux_json(const std::string &name, const Line &line) {
    std::string path = "[";
    for (const std::string &part : line.path) {
        path += (path.size() > 1 ? "," : "") + json_string(part);
    }
    const std::string total = line.total ? std::to_string(*line.total) : "null";
    return R"({"kind":"progress","call":)" + json_string(name) + R"(,"path":)" + path +
           R"(],"unit":)" + json_string(line.label) + R"(,"count":)" + std::to_string(line.count) +
           R"(,"total":)" + total + R"(,"elapsed_s":)" + aux_json_number(line.elapsed) +
           R"(,"eta_s":)" + aux_json_number(aux_eta(line)) + R"(,"done":)" +
           (line.done ? "true" : "false") + "}\n";
}


// The display -------------------------------------------------------------------------------------

/// How the display is made: on a terminal, as plain lines, or as records.
enum class Mode { tty, plain, json };

Mode aux_mode(const terminal::Style &style) {
    return output_format() == OutputFormat::json ? Mode::json : style.tty ? Mode::tty : Mode::plain;
}

/// The sequence that moves up over the block of the terminal and clears from there on.
std::string aux_erase(Manager &m) {
    // text that went unprotected over the block: the new block starts on a clean line below it
    if (const int dirty = m.dirty.exchange(0); dirty != 0) {
        m.drawn_lines = 0;
        return dirty == 2 ? "\n" : "";
    }
    return m.drawn_lines > 0 ? "\x1b[" + std::to_string(m.drawn_lines) + "A\r\x1b[J" : "";
}

/// Prints text on standard error; the caller has taken the block off the terminal.
void aux_out(std::string_view text) {
    if (!text.empty()) {
        terminal::write_unhooked(terminal::Stream::err, text);
    }
}

/// Draws the block of the display root in place of the one drawn before, `before` above it.
void aux_draw(Manager &m, const Node &root, double now, const terminal::Style &style,
              const std::string &before = "") {
    std::vector<Line> lines;
    aux_walk(root, now, aux_depth_limit(), lines);
    const std::string block = terminal::block(aux_head(aux_name(root)), terminal::Role::info,
                                              aux_texts(lines, style, aux_width()), style);
    aux_out(aux_erase(m) + before + block);
    m.drawn_lines = static_cast<int>(std::count(block.begin(), block.end(), '\n'));
    m.block_shown = true;
    m.last_draw = now;
}

/// Takes the block from the terminal.
void aux_clear(Manager &m) {
    aux_out(aux_erase(m));
    m.drawn_lines = 0;
    m.block_shown = false;
}

/// The final lines of `keep` levels that waited for the first output, as text in a mode.
std::string aux_flush(Manager &m, const Node &root, Mode mode, const terminal::Style &style) {
    std::string out;
    for (const Line &line : m.pending) {
        out += mode == Mode::json ? aux_json(aux_name(root), line)
                                  : aux_plain(aux_name(root), line, style);
    }
    m.pending.clear();
    return out;
}

/// The lines of a plain or JSON update: the outermost loop, or every loop as a record.
std::string aux_update_text(const Node &root, double now, Mode mode, const terminal::Style &style) {
    if (mode == Mode::plain) {
        return aux_plain(aux_name(root), aux_line(root, now, false), style);
    }
    std::vector<Line> lines;
    aux_walk(root, now, std::numeric_limits<int>::max(), lines);
    std::string out;
    for (const Line &line : lines) {
        out += aux_json(aux_name(root), line);
    }
    return out;
}

/// One update of the display at a moment, under the lock: draws, writes a plain line or the
/// records of every level, if their time has come.
void aux_update(Manager &m, double now) {
    // the outermost loop; nothing before its first second
    Node *root = aux_display_root(m);
    if (root == nullptr) {
        return;
    }
    const detail::ProgressTiming t = m.times();
    if (root != m.cadence_root) {
        m.cadence_root = root;
        m.last_plain = root->start;
        m.last_draw = root->start - 1;
    }
    if (now - root->start < t.first) {
        return;
    }
    const terminal::Style style = terminal::style(terminal::Stream::err);
    const Mode mode = aux_mode(style);
    // a terminal: the block, at most ten times per second, with the kept lines above it
    if (mode == Mode::tty) {
        if (now - m.last_draw >= t.redraw) {
            aux_draw(m, *root, now, style, aux_flush(m, *root, mode, style));
        }
        return;
    }
    // else: every few seconds, the outermost loop as a line, or every loop as a record
    if (now - m.last_plain >= t.plain) {
        m.last_plain = now;
        aux_out(aux_flush(m, *root, mode, style) + aux_update_text(*root, now, mode, style));
    }
}


// The loops ---------------------------------------------------------------------------------------

/// Puts a loop in the tree: under the loop running on this thread, else under the newest one of
/// another thread, and makes it the loop of this thread.
void aux_enter(Node &n, const std::atomic<std::size_t> &count, std::optional<std::size_t> total,
               const std::string &unit, const ProgressOptions &options, const detail::Call *frame,
               const std::optional<std::string> &call) {
    // what the loop counts
    n.count = &count;
    n.total = total;
    n.unit = unit;
    n.keep = options.keep;
    n.owner = std::this_thread::get_id();
    // its start, and its parent: the loop of this thread, else the newest one of another thread
    Manager &m = aux_manager();
    const std::lock_guard<std::mutex> lock(m.mutex);
    n.start = m.now();
    const auto running = m.current.find(n.owner);
    n.parent = running == m.current.end() ? nullptr : running->second;
    for (auto it = m.live.rbegin(); n.parent == nullptr && it != m.live.rend(); ++it) {
        if (!(*it)->adopted && (*it)->owner != n.owner) {
            n.parent = *it;
            n.adopted = true;
        }
    }
    // its level, its header if it is the outermost, and its place in the tree
    n.depth = n.parent == nullptr ? 0 : n.parent->depth + 1;
    n.given = options.name;
    n.fallback = options.fallback;
    n.frame = frame;
    n.named = call.has_value() || n.parent != nullptr;
    n.header = n.parent == nullptr && call ? aux_header(n.given, *call, n.fallback) : "";
    if (n.parent != nullptr) {
        n.parent->children.push_back(&n);
    }
    n.previous = n.parent != nullptr && !n.adopted ? n.parent : nullptr;
    m.current[n.owner] = &n;
    m.live.push_back(&n);
}

/// The look at the clock after `done` steps: updates the display and returns the step of the next
/// look, about 50 ms of steps ahead and at most twice as far as so far; the lock is not waited
/// for, a loop that finds it taken looks again at the next step.
std::size_t aux_tick(Node &n, std::size_t done) noexcept {
    try {
        Manager &m = aux_manager();
        std::unique_lock<std::mutex> lock(m.mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            return done + 1;
        }
        const double now = m.now();
        const double elapsed = now - n.start;
        const double pace = elapsed > 0 && !m.clock ? static_cast<double>(done) / elapsed : 0.0;
        const std::size_t gap = std::clamp<std::size_t>(static_cast<std::size_t>(pace * 0.05), 1,
                                                        std::max<std::size_t>(done, 1));
        if (!n.detached) {
            aux_update(m, now);
        }
        return done + (m.clock ? 1 : gap);
    } catch (...) { // NOLINT(bugprone-empty-catch): the display never ends a computation
        return std::numeric_limits<std::size_t>::max();
    }
}

/// Replaces the clock and the timing of the display, which starts over.
void aux_reset(Manager &m, std::function<double()> clock,
               std::optional<detail::ProgressTiming> timing) {
    m.clock = std::move(clock);
    m.timing = timing;
    m.cadence_root = nullptr;
    m.pending.clear();
}

/// Takes a loop out of the tree: its thread's loop is the one before, the parent forgets it, and
/// its children go on without it.
void aux_leave(Manager &m, Node &n) {
    // the loop of its thread is the one before, wherever it ends; no loop still points to it
    for (Node *x : m.live) {
        x->previous = x->previous == &n ? n.previous : x->previous;
    }
    const auto running = m.current.find(n.owner);
    if (running != m.current.end() && running->second == &n) {
        if (n.previous == nullptr) {
            m.current.erase(running);
        } else {
            running->second = n.previous;
        }
    }
    m.live.erase(std::remove(m.live.begin(), m.live.end(), &n), m.live.end());
    if (n.parent != nullptr) {
        auto &siblings = n.parent->children;
        siblings.erase(std::remove(siblings.begin(), siblings.end(), &n), siblings.end());
    }
    for (Node *c : n.children) {
        c->detached = true;
        c->parent = nullptr;
    }
}


// The ends of loops -------------------------------------------------------------------------------

/// The end of an outermost loop: the block gives way to its final line, if it ran long enough.
void aux_end_root(Manager &m, const Node &n, double now, const terminal::Style &style) {
    const Mode mode = aux_mode(style);
    const Line line = aux_line(n, now, true);
    const std::string kept = aux_flush(m, n, mode, style);
    aux_clear(m);
    const std::string last = mode == Mode::tty
                                 ? terminal::block(aux_head(aux_name(n)), terminal::Role::info,
                                                   aux_texts({line}, style, aux_width()), style)
                             : mode == Mode::plain ? aux_plain(aux_name(n), line, style)
                                                   : aux_json(aux_name(n), line);
    aux_out(kept + last);
    m.cadence_root = m.cadence_root == &n ? nullptr : m.cadence_root;
}

/// The end of an inner loop: a record in JSON, its final line if it is kept, the block without it.
void aux_end_inner(Manager &m, const Node &n, const Node &root, double now,
                   const terminal::Style &style) {
    const Mode mode = aux_mode(style);
    const Line line = aux_line(n, now, true);
    const std::string kept = aux_flush(m, root, mode, style);
    if (mode == Mode::json || (n.keep && mode == Mode::plain)) {
        aux_out(kept + (mode == Mode::json ? aux_json(aux_name(root), line)
                                           : aux_plain(aux_name(root), line, style)));
    } else if (mode == Mode::tty && (n.keep || now - m.last_draw >= m.times().redraw)) {
        // the level leaves the block, its final line stays above it if it is kept
        const std::string text = n.keep ? aux_plain(aux_name(root), line, style) : "";
        aux_draw(m, root, now, style, kept + text);
    }
}

/// The end of a loop at a moment: its final line, if the run was long enough to show anything;
/// the final line of a kept level before that waits for the first output.
void aux_end(Manager &m, Node &n, double now) {
    const Node *root = aux_root_of(&n);
    if (now - root->start < m.times().first && !m.block_shown) {
        if (n.keep && n.parent != nullptr) {
            m.pending.push_back(aux_line(n, now, true));
        } else if (n.parent == nullptr) {
            m.pending.clear();
            m.cadence_root = m.cadence_root == &n ? nullptr : m.cadence_root;
        }
        return;
    }
    const terminal::Style style = terminal::style(terminal::Stream::err);
    if (n.parent == nullptr) {
        aux_end_root(m, n, now, style);
    } else {
        aux_end_inner(m, n, *root, now, style);
    }
}

/// A loop ends: it leaves the tree, and its final line is shown.
void aux_finish(Node &n) noexcept {
    try {
        Manager &m = aux_manager();
        const std::lock_guard<std::mutex> lock(m.mutex);
        // a loop whose parent ended first shows nothing; the others leave, then show their line
        const bool shown = !n.detached;
        const double now = m.now();
        aux_leave(m, n);
        if (shown) {
            aux_end(m, n, now);
        }
    } catch (...) { // NOLINT(bugprone-empty-catch): the display never ends a computation
    }
}

/// Waits for the lock for about 5 ms in short spins; whether it is held.
bool aux_spin(std::unique_lock<std::mutex> &lock) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    while (!lock.try_lock()) {
        if (std::chrono::steady_clock::now() >= until) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

/// Handles text between the clearing of the block and its drawing again; false if there is none
/// to protect, or the lock stays taken (the text then goes unprotected, the display marked).
bool aux_write_between(terminal::Stream stream, std::string_view text) {
    // the lock is waited for a few ms only (a thread holding Python's GIL must not deadlock)
    Manager &m = aux_manager();
    std::unique_lock<std::mutex> lock(m.mutex, std::defer_lock);
    if (!aux_spin(lock)) {
        // unprotected text: the next block starts on a clean line below it
        m.dirty = text.ends_with('\n') ? 1 : 2;
        return false;
    }
    Node *root = m.drawn_lines > 0 ? aux_display_root(m) : nullptr;
    if (root == nullptr) {
        return false;
    }
    aux_clear(m);
    terminal::write_unhooked(stream, text);
    aux_draw(m, *root, m.now(), terminal::style(terminal::Stream::err));
    return true;
}

/// The name of the user's call if a setting of verbose names a function (then it decides whether
/// the loop shows); else none, and the name is looked up when the loop is first shown.
std::optional<std::string> aux_call_if_needed(const ProgressOptions &options) {
    if (options.verbose || !verbose_names_functions()) {
        return std::nullopt;
    }
    return detail::active_call_names().call;
}

} // namespace

/// What a counting loop keeps for the display.
struct Progress::Impl {
    Node node;
    std::atomic<bool> finished{false};

    /// The node of a loop, entered in the tree.
    Impl(const std::atomic<std::size_t> &count, std::optional<std::size_t> total,
         const std::string &unit, const ProgressOptions &options, const detail::Call *frame,
         const std::optional<std::string> &call) {
        aux_enter(node, count, total, unit, options, frame, call);
    }
};


// ===========================================  MAIN  =========================================== //

Progress::Progress(std::optional<std::size_t> total, std::string unit,
                   const ProgressOptions &options)
    : total_(total), unit_(std::move(unit)) {
    // 1. the user's call, looked up now only if a setting names a function; else when first shown
    const std::optional<std::string> call = aux_call_if_needed(options);
    const bool shown = verbose(Output::progress, call.value_or(""), options.verbose);
    // 2. not shown: the counter only
    next_check_ = shown ? 0 : std::numeric_limits<std::size_t>::max();
    // 3. shown: a node in the tree of loops
    if (shown) {
        impl_ =
            std::make_unique<Impl>(count_, total_, unit_, options, detail::calls().innermost, call);
    }
}

Progress::~Progress() {
    // 1. the line ends at the count reached
    finish();
}

void Progress::check(std::size_t done) noexcept {
    // 1. nothing is shown: no further look at the clock
    if (impl_ == nullptr) {
        next_check_ = std::numeric_limits<std::size_t>::max();
        return;
    }
    // 2. the display is updated, and the next look at the clock set
    next_check_ = aux_tick(impl_->node, done);
}

void Progress::finish() noexcept {
    // 1. once
    if (impl_ == nullptr || impl_->finished.exchange(true)) {
        return;
    }
    // 2. no further look at the clock, and the loop leaves the display
    next_check_ = std::numeric_limits<std::size_t>::max();
    aux_finish(impl_->node);
}


namespace detail {

void set_progress_clock(std::function<double()> clock, std::optional<ProgressTiming> timing) {
    // 1. the display, under its lock
    Manager &m = aux_manager();
    const std::lock_guard<std::mutex> lock(m.mutex);
    // 2. the clock and the timing, and the display starts over
    aux_reset(m, std::move(clock), timing);
}

bool progress_write(terminal::Stream stream, std::string_view text) {
    // 1. nothing to protect while no block is drawn
    if (!aux_manager().block_shown.load(std::memory_order_relaxed)) {
        return false;
    }
    // 2. the text between the clearing of the block and its drawing again
    return aux_write_between(stream, text);
}

} // namespace detail
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
