// lazy_rank - a ranking of keys produced front to back, for reductions that read its first entries
//
// The ranking is the stable order of the keys, the smaller first, ties in index order. It is the
// same order as a stable sort of the indices, but only the part that is asked for is sorted: a
// selection of a growing prefix, then a sort of that prefix. A ranking read to its first k
// entries costs O(m + k log k) instead of O(m log m). Keys are not NaN.
//
// Syntax:
//           LazyRank rank(keys);
//           LazyRank rank(entries);
//           const auto &entry = rank.peek();
//           rank.pop();
//           bool done = rank.empty();
//
// See also: reduce_adaptive.cpp, priv_poly_ops.cpp

// Authors:       Claude Sonnet 5.5
// Written:       12-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the order is MATLAB's sort (stable); the laziness is CORA.cpp's.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cora {

class LazyRank {
  public:
    using Entry = std::pair<double, std::size_t>; ///< the key and the index

    /// The ranking of the keys 0, 1, ...
    explicit LazyRank(const std::vector<double> &key) : entries_(key.size()) {
        for (std::size_t i = 0; i < key.size(); ++i) {
            entries_[i] = {key[i], i};
        }
    }

    /// The ranking of the entries (key, index); the indices must be increasing.
    explicit LazyRank(std::vector<Entry> &&entries) : entries_(std::move(entries)) {}

    /// Whether every entry has been popped.
    bool empty() const { return pos_ == entries_.size(); }

    /// The next entry (not empty); the entries up to it are sorted.
    const Entry &peek() {
        if (pos_ == sorted_) {
            extend();
        }
        return entries_[pos_];
    }

    void pop() { ++pos_; }

  private:
    static bool less(const Entry &a, const Entry &b) {
        if (a.first != b.first) {
            return a.first < b.first;
        }
        return a.second < b.second;
    }

    /// Sorts the next block: at least 256 entries, four times as many as are sorted already; the
    /// last block takes whatever remains once it is less than twice as long. A consumer that reads
    /// past the first block of a long ranking usually reads most of it, so the rest is then sorted
    /// at once by the bytes of the keys.
    void extend() {
        std::size_t end = std::max<std::size_t>(256, 4 * sorted_);
        if (2 * end >= entries_.size()) {
            end = entries_.size();
        }
        if (sorted_ > 0 && entries_.size() - sorted_ >= kBytes && sort_by_bytes(sorted_)) {
            sorted_ = entries_.size();
            return;
        }
        const auto from = entries_.begin() + static_cast<std::ptrdiff_t>(sorted_);
        const auto to = entries_.begin() + static_cast<std::ptrdiff_t>(end);
        if (end < entries_.size()) {
            std::nth_element(from, to, entries_.end(), less);
        }
        std::sort(from, to, less);
        sorted_ = end;
    }

    /// Sorts the entries from `first` in the order of `less`: a radix sort on the bytes of the
    /// keys, equal keys by their index afterwards. False, nothing done, for a key with its sign bit
    /// set or a NaN, whose bytes do not order it.
    bool sort_by_bytes(std::size_t first) {
        const std::size_t size = entries_.size() - first;
        const auto bytes = [](const Entry &e) {
            std::uint64_t k = 0;
            std::memcpy(&k, &e.first, sizeof k);
            return k;
        };
        // how many keys have each value of each byte; 0x7ff0... is infinity
        std::array<std::array<std::size_t, 256>, 8> count{};
        for (std::size_t i = first; i < entries_.size(); ++i) {
            const std::uint64_t k = bytes(entries_[i]);
            if (k > 0x7ff0000000000000ULL) {
                return false;
            }
            for (std::size_t b = 0; b < 8; ++b) {
                ++count[b][(k >> (8 * b)) & 255U];
            }
        }
        std::vector<Entry> other(size);
        Entry *from = entries_.data() + first, *to = other.data();
        for (std::size_t b = 0; b < 8; ++b) {
            // the counts become the first place of each value
            std::size_t place = 0;
            bool one = false;
            for (std::size_t &c : count[b]) {
                one = one || c == size;
                place += std::exchange(c, place);
            }
            // a byte that all keys share orders nothing
            if (one) {
                continue;
            }
            for (std::size_t i = 0; i < size; ++i) {
                to[count[b][(bytes(from[i]) >> (8 * b)) & 255U]++] = from[i];
            }
            std::swap(from, to);
        }
        if (from != entries_.data() + first) {
            std::copy(from, from + size, entries_.data() + first);
        }
        // equal keys: by their index
        for (std::size_t i = first, j = first; i < entries_.size(); i = j) {
            for (j = i + 1; j < entries_.size() && entries_[j].first == entries_[i].first; ++j) {
            }
            if (j - i > 1) {
                std::sort(entries_.begin() + static_cast<std::ptrdiff_t>(i),
                          entries_.begin() + static_cast<std::ptrdiff_t>(j), less);
            }
        }
        return true;
    }

    /// The length from which the rest is sorted by bytes.
    static constexpr std::size_t kBytes = 2048;

    std::vector<Entry> entries_;
    std::size_t pos_ = 0, sorted_ = 0;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
