// display - trajectories as their block and their JSON object
//
// The header counts the trajectories, their realizations and the time points; the fields are the
// inputs u, the states x and the outputs y, each as the first and the last run (its time points
// cut as a large matrix) and its shape with the names of the axes, "(5 runs × 1001 time points × 2
// states)" (an axis of one realization left out), the time vector t, the sampling time, the name
// and the locations of a hybrid run. Trajectories are data of
// simulations or measurements and are not printed as code.
//
// Syntax:
//           std::string text = traj.display();
//           std::cout << traj;
//           Record r = traj.record();
//
// Inputs:
//           traj - trajectories
//
// Outputs:
//           text - the block "Trajectory (3 trajectories, 11 time points):" and the fields
//           r - the class, the summary and the fields u, x, y, t, time_step, name and locations
//
// See also: cora/global/display.h, Trajectory

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Laura Luetzow
// CORA: global/classes/@trajectory/printTrajectory.m
// CORA.cpp: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names of the axes of an array of the runs: (runs, time points, values) or (runs,
/// realizations, time points, values), the values named `value` ("state").
std::vector<std::string> aux_axes(const std::optional<Tensor> &array, const std::string &value) {
    if (!array || array->ndim() < 3) {
        return {};
    }
    return array->ndim() == 3 ? std::vector<std::string>{"run", "time point", value}
                              : std::vector<std::string>{"run", "realization", "time point", value};
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Record Trajectory::record() const {
    // check inputs
    InputChecks checks;

    // 1. the sizes: trajectories, realizations if more than one, time points
    std::string summary = counted(M_, "trajectory", "trajectories");
    summary += S_ > 1 ? ", " + counted(S_, "realization") : "";
    summary += ", " + counted(K_, "time point");

    // 2. result: the arrays, the times and the name; code does not build data
    return Record{.type = "Trajectory",
                  .summary = summary,
                  .fields = {{"u", optional_field(u_), RecordField::plain, aux_axes(u_, "input")},
                             {"x", optional_field(x_), RecordField::plain, aux_axes(x_, "state")},
                             {"y", optional_field(y_), RecordField::plain, aux_axes(y_, "output")},
                             {"t", Tensor::from_data(t_, {int64_t(t_.size())})},
                             {"time_step", time_step_},
                             {"name", name_.empty() ? RecordValue() : RecordValue(name_)},
                             {"locations", optional_field(locations_), RecordField::integer}},
                  .printable = false};
}


std::string Trajectory::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
