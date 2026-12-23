// priv_time_grid - the times of the control periods of a neural network controlled system
//
// The times t0, t0 + h, ..., t1 with a shorter last step if h does not divide t1 - t0; the one
// grid that reach and simulate of NeurNetContrSys share.
//
// Syntax:
//           std::vector<double> t = priv_time_grid(t0, t1, h);
//
// Inputs:
//           t0 - the start time
//           t1 - the end time
//           h - the step size
//
// Outputs:
//           t - the times t0, t0 + h, ..., t1
//
// See also: neur_net_contr_sys.h, reach.cpp, simulate.cpp

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the two files of CORA that build this grid are one function here
// CORA.cpp: coracpp/neurNetContrSys/time_grid

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv.h"

#include <cstddef>
#include <vector>

namespace cora::dynamics {

/// The times t0, t0 + h, ..., t1 with a shorter last step if h does not divide t1 - t0.
inline std::vector<double> priv_time_grid(double t0, double t1, double h) {
    const int steps = priv_num_steps(t1 - t0, h);
    std::vector<double> t;
    t.reserve(std::size_t(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        t.push_back(t0 + i * h);
    }
    t.push_back(t1);
    return t;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
