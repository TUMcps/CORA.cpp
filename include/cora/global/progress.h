// progress - the progress line of a long loop, and the nesting of loops that show one
//
// A loop that may take seconds counts its steps, `for (std::size_t k : progress(n, "steps"))`, or
// `Progress p(n, "regions")` and `p.step()` where a range cannot be split (a parallel loop, one
// atomic increment), and shows them on standard error. On a terminal the loops draw one line per
// level under the header "CORA progress (<call>):", rewritten in place up to ten times per second,
// and only after the first second; a loop inside another one's loop is a level under it (a
// parallel inner loop attaches to the loop that started it), and its line disappears when it ends
// unless `keep` is set. At most CORA_PROGRESS_DEPTH levels (default 3) are drawn, parallel
// siblings beyond that many lines are one line. Without a terminal only the outermost level writes
// a plain line every CORA_PROGRESS_INTERVAL seconds (default 10) and one at the end; with
// set_output(OutputFormat::json) every level writes one record per update. A message printed
// meanwhile clears the lines, prints, and draws them again. The kind `progress` of verbose.h
// switches it off, to the counter alone.
//
// Syntax:
//           for (std::size_t k : progress(n, "steps")) { ... }
//           for (const auto &region : progress(regions, "regions")) { ... }
//           for (std::size_t k : progress(std::nullopt, "iterations")) { ... }
//           Progress p(n, "regions");
//           Progress p(n, "regions", {.keep = true});
//           p.step();
//           p.step(count);
//           p.finish();
//           std::size_t done = p.count();
//
// Inputs:
//           n - the number of steps; none (std::nullopt) if it is not known, then the line shows
//               the count and the time, without a bar or an estimate
//           regions - any range with a size; its elements are visited
//           unit - what is counted, the label of the line ("steps"); aligned in one column
//           options - keep: whether the final line of an inner level stays; verbose: the call's
//             own setting of the `progress` switch; name: the name in the header, else the
//             call's name (the function the user called), else fallback
//           count - how many steps are done at once; optional, default: 1
//
// Outputs:
//           done - the steps counted so far
//
// See also: cora/global/verbose.h, cora/global/terminal.h, cora/global/table.h

// Authors:       Claude Sonnet 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no progress bar.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/terminal.h"

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>

namespace cora {
// The counter -------------------------------------------------------------------------------------

/// What a progress line takes besides what it counts.
struct ProgressOptions {
    /// Whether the final line of an inner level stays after its loop ends.
    bool keep = false;
    /// The call's own setting of the `progress` switch; none: the switches of verbose.h decide.
    std::optional<bool> verbose = std::nullopt;
    /// The name in the header; none: the function the user called.
    std::string name = "";
    /// The name in the header outside a call of the library: the script or function (Python), else
    /// the program.
    std::string fallback = "";
};

/// A counter of steps that shows its progress, and nests under the loop that runs it.
class Progress {
  public:
    /// Starts counting `total` steps (none if unknown) of what `unit` names.
    Progress(std::optional<std::size_t> total, std::string unit,
             const ProgressOptions &options = {});

    /// Ends the line at the count reached.
    ~Progress();

    /// A counter cannot be copied.
    Progress(const Progress &) = delete;

    /// A counter cannot be assigned.
    Progress &operator=(const Progress &) = delete;

    /// Counts `n` steps; the clock is read only every few of them.
    void step(std::size_t n = 1) noexcept {
        const std::size_t done = count_.fetch_add(n, std::memory_order_relaxed) + n;
        if (done >= next_check_.load(std::memory_order_relaxed)) {
            check(done);
        }
    }

    /// Ends the line now, at the count reached; a second call does nothing.
    void finish() noexcept;

    /// The steps counted so far.
    std::size_t count() const noexcept { return count_.load(std::memory_order_relaxed); }

    /// The number of steps, none if it is not known.
    std::optional<std::size_t> total() const noexcept { return total_; }

    /// What is counted.
    const std::string &unit() const noexcept { return unit_; }

  private:
    struct Impl;

    /// Reads the clock and updates the display (the slow path of step).
    void check(std::size_t done) noexcept;

    std::atomic<std::size_t> count_{0};
    std::atomic<std::size_t> next_check_{0};
    std::optional<std::size_t> total_;
    std::string unit_;
    std::unique_ptr<Impl> impl_;
};


// The loops ---------------------------------------------------------------------------------------

/// A range that counts its steps on a Progress while it is walked.
template <std::ranges::range R>
class ProgressRange {
  public:
    /// The iterator of the loop: each increment is one counted step.
    class Iterator {
      public:
        /// A single pass over the range.
        using iterator_category = std::input_iterator_tag;
        /// The type of an element.
        using value_type = std::ranges::range_value_t<R>;
        /// The type of a distance between two positions.
        using difference_type = std::ptrdiff_t;
        /// No pointer to an element.
        using pointer = void;
        /// What dereferencing gives.
        using reference = std::ranges::range_reference_t<R>;

        /// The first element of the range.
        Iterator(ProgressRange *owner, std::ranges::iterator_t<R> at) : owner_(owner), at_(at) {}

        /// The element.
        reference operator*() const { return *at_; }

        /// The next element; the step before is done.
        Iterator &operator++() {
            ++at_;
            owner_->progress_.step();
            return *this;
        }

        /// The next element (the value is not used).
        void operator++(int) { ++*this; }

        /// Whether the end of the range is reached.
        bool operator==(std::default_sentinel_t /*end*/) const {
            return at_ == std::ranges::end(owner_->range_);
        }

      private:
        ProgressRange *owner_;
        std::ranges::iterator_t<R> at_;
    };

    /// Counts the steps of `range` (`total` of them, none if unknown).
    ProgressRange(R &&range, std::optional<std::size_t> total, std::string unit,
                  const ProgressOptions &options)
        : range_(std::forward<R>(range)), progress_(total, std::move(unit), options) {}

    /// The first element.
    Iterator begin() { return Iterator(this, std::ranges::begin(range_)); }

    /// The end.
    std::default_sentinel_t end() const { return {}; }

  private:
    R range_;
    Progress progress_;
};

/// The elements of a range, with the progress of the loop over it.
template <std::ranges::range R>
auto progress(R &&range, std::string unit, const ProgressOptions &options = {}) {
    std::optional<std::size_t> total;
    if constexpr (std::ranges::sized_range<R>) {
        total = static_cast<std::size_t>(std::ranges::size(range));
    }
    return ProgressRange<R>(std::forward<R>(range), total, std::move(unit), options);
}

/// The indices 0, ..., n-1 (none for a negative n), with the progress of the loop over them.
template <std::integral I>
auto progress(I n, std::string unit, const ProgressOptions &options = {}) {
    const std::size_t count = n < 0 ? 0 : static_cast<std::size_t>(n);
    return ProgressRange<std::ranges::iota_view<std::size_t, std::size_t>>(
        std::ranges::iota_view<std::size_t, std::size_t>(0, count), count, std::move(unit),
        options);
}

/// The indices 0, 1, 2, ... without an end: the loop breaks, and the line shows the count.
inline auto progress(std::nullopt_t /*unknown*/, std::string unit,
                     const ProgressOptions &options = {}) {
    return ProgressRange<std::ranges::iota_view<std::size_t>>(
        std::ranges::iota_view<std::size_t>(0), std::nullopt, std::move(unit), options);
}


// The clock of the tests --------------------------------------------------------------------------

namespace detail {

/// The moments of the display: the delay before the first one, the shortest time between two
/// redraws on a terminal and between two plain lines (seconds), set for the tests.
struct ProgressTiming {
    /// The delay before the first display.
    double first = 1.0;
    /// The shortest time between two redraws on a terminal.
    double redraw = 0.1;
    /// The time between two plain lines.
    double plain = 10.0;
};

/// Replaces the clock of the progress lines (seconds; empty: the steady clock) and their timing
/// (none: the default and CORA_PROGRESS_INTERVAL); the display of the running loops starts over.
void set_progress_clock(std::function<double()> clock, std::optional<ProgressTiming> timing = {});

/// Handles the text of a stream while a progress line is shown: clears the lines, prints the
/// text, draws them again; false (nothing printed) if none is shown.
bool progress_write(terminal::Stream stream, std::string_view text);

} // namespace detail
} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
