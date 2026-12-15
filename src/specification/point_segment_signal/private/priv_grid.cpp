// priv_grid - the time points of several signals merged, with the piece of each on every piece
//
// The grid is the union of the time points, compared exactly. On piece 2j of the grid (its time
// point j) an operand reads its value at that time: its point value if the time is one of its
// points, else the value of its interval around it; on piece 2j+1 (the interval after point j) it
// reads the value of its interval that contains it.
//
// Syntax:
//           SignalGrid g = priv_grid(time_points);
//
// Inputs:
//           time_points - the time points of each operand, each starting at 0 and increasing
//
// Outputs:
//           g - the merged time points, and per operand the index of its piece on each piece
//
// See also: priv.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the merge of the time points that every pointwise operation of a signal shares

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/point_segment_signal/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The union of the time points, increasing and each once.
std::vector<double> aux_union(const std::vector<const std::vector<double> *> &time_points) {
    std::vector<double> times;
    for (const std::vector<double> *t : time_points) {
        times.insert(times.end(), t->begin(), t->end());
    }
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    return times;
}

/// The index into the values of a signal with the time points t of its piece on each grid piece.
std::vector<std::size_t> aux_pieces(const std::vector<double> &t,
                                    const std::vector<double> &times) {
    std::vector<std::size_t> pieces(2 * times.size());
    std::size_t k = 0;
    for (std::size_t j = 0; j < times.size(); ++j) {
        // the last time point of the signal at or before the grid's point j
        while (k + 1 < t.size() && t[k + 1] <= times[j]) {
            ++k;
        }
        pieces[2 * j] = t[k] == times[j] ? 2 * k : 2 * k + 1;
        pieces[2 * j + 1] = 2 * k + 1;
    }
    return pieces;
}

} // namespace


// ===========================================  MAIN  =========================================== //

SignalGrid priv_grid(const std::vector<const std::vector<double> *> &time_points) {
    // 1. the union of the time points
    SignalGrid grid{aux_union(time_points), {}};
    grid.pieces.reserve(time_points.size());

    // 2. the piece of each operand on every piece of the grid
    for (const std::vector<double> *t : time_points) {
        grid.pieces.push_back(aux_pieces(*t, grid.times));
    }
    // 3. the grid
    return grid;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
