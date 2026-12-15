// find_intervals - the maximal intervals of the cells of a finite signal that satisfy a condition
//
// The closed intervals [start, stop], in order, that the runs of cells whose value satisfies cond
// cover: a run starts at 0 or at the end of the cell before it and stops at the end of its last
// cell, where at already reads the next cell. No condition is Error::wrong_value.
//
// Syntax:
//           std::vector<StlInterval> I = s.find_intervals(cond);
//
// Inputs:
//           cond - the condition on a value
//
// Outputs:
//           I - the closed intervals of the runs, empty if there is none
//
// Guarantee: exact
//
// See also: until, max

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/findIntervals.m
// CORALean: Specification/FiniteSignal/Operations/FindIntervals.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of FiniteSignal::find_intervals is wrong.
template <class Cond>
void aux_check_inputs(const Cond &cond) {
    if (!(cond)) {
        CORA_FAIL(Error::wrong_value, std::string("there must be a condition"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
std::vector<StlInterval> FiniteSignal<V>::find_intervals(const std::function<bool(V)> &cond) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(cond);
    }

    // 1. no run yet: a run may start at 0
    std::vector<StlInterval> found;
    double start = 0;
    // 2. a run starts at a rising edge and stops at a falling one, at the end of the cell
    for (std::size_t i = 0; i + 1 < time_.size(); ++i) {
        if (!cond(value_[i]) && cond(value_[i + 1])) {
            start = time_[i];
        }
        if (cond(value_[i]) && !cond(value_[i + 1])) {
            found.emplace_back(start, time_[i]);
        }
    }
    // 3. the last run may hold up to the duration
    if (cond(value_.back())) {
        found.emplace_back(start, time_.back());
    }
    // 4. the intervals in order
    return found;
}

template std::vector<StlInterval>
FiniteSignal<bool>::find_intervals(const std::function<bool(bool)> &) const;
template std::vector<StlInterval>
FiniteSignal<Kleene>::find_intervals(const std::function<bool(Kleene)> &) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
