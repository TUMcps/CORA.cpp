// reach_set_record - the fields of a reachable set: algorithm, steps, time span, sets, time
//
// The block of a reachable set shows the algorithm that computed it, the number of steps (the sets
// over the steps; in discrete time the time points after the first), the time span [t_0, t_K], the
// class of the sets and the computing time (format_duration); an algorithm or a time that was not
// recorded is not shown. JSON has the sets too, time_interval and time_point, each with its fields.
// Code does not build a reachable set: it is the result of a computation.
//
// Syntax:
//           Record r = detail::reach_set_record(time_interval, time_point, time_step, time,
//                                               time_interval_times, algorithm, computing_time);
//
// Inputs:
//           time_interval - the records of the sets over the steps
//           time_point - the records of the sets at the step times
//           time_step - the step size; 0 for an adaptive one
//           time - the step times of an adaptive step size; empty otherwise
//           time_interval_times - the times of the sets over the steps after a jump, or none
//           algorithm - the name of the algorithm, any string; "" if none was recorded
//           computing_time - the time the algorithm took, in seconds; 0 if none was recorded
//
// Outputs:
//           r - the class "ReachSet", the summary and the fields
//
// See also: ReachSet, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's reachSet has no display of its own; its struct shows the fields

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/cont_dynamics.h"
#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The first and the last time of the sets: of the step times, of the times after a jump, else of
/// the steps of the step size.
std::pair<double, double> aux_time_span(int64_t steps, double time_step,
                                        const std::vector<double> &time,
                                        const std::vector<TimeRange> &times) {
    if (!time.empty()) {
        return {time.front(), time.back()};
    }
    if (!times.empty()) {
        return {times.front()[0], times.back()[1]};
    }
    return {0.0, double(steps) * time_step};
}

/// The dimension and the class of the sets: of the first set, none without one.
std::pair<std::string, std::string> aux_sets(const std::vector<Record> &time_interval,
                                             const std::vector<Record> &time_point) {
    const std::vector<Record> &any = time_point.empty() ? time_interval : time_point;
    if (any.empty()) {
        return {"no sets", ""};
    }
    return {any.front().summary.substr(0, any.front().summary.find(',')), any.front().type};
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Record reach_set_record(const std::vector<Record> &time_interval,
                                          const std::vector<Record> &time_point, double time_step,
                                          const std::vector<double> &time,
                                          const std::vector<TimeRange> &time_interval_times,
                                          const std::string &algorithm, double computing_time) {
    // 1. the steps: the sets over them, else the time points after the first
    const int64_t steps =
        std::max<int64_t>(int64_t(time_interval.size()), int64_t(time_point.size()) - 1);
    // 2. the time span, the dimension and the class of the sets
    const auto [t0, t1] = aux_time_span(steps, time_step, time, time_interval_times);
    const auto [dimension, set_class] = aux_sets(time_interval, time_point);
    // 3. result: what was computed and how, the sets in JSON only
    return Record{
        .type = "ReachSet",
        .summary = dimension + ", " + counted(steps, "step"),
        .fields = {{"algorithm", algorithm.empty() ? RecordValue() : RecordValue(algorithm)},
                   {"steps", steps},
                   {"time_span", Tensor::from_data({t0, t1}, {2})},
                   {"set_class", set_class.empty() ? RecordValue() : RecordValue(set_class)},
                   {"computing_time",
                    algorithm.empty() ? RecordValue() : RecordValue(computing_time),
                    RecordField::duration},
                   {"time_interval", time_interval, RecordField::hidden},
                   {"time_point", time_point, RecordField::hidden}},
        .variable = "R",
        .printable = false};
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
