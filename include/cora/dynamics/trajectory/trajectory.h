// trajectory - the class of measured or simulated trajectories
//
//           T = (u, x, y, t): M trajectories of S realizations over K time points
//
// One object holds M trajectories of K time points that share the time vector: the nominal inputs u
// (M, K_u, m) with K_u = K or K - 1, the states x (M, S, K_x, n) with K_x = K or 1, and the outputs
// y (M, S, K, p), S realizations of each, which start from the same state under the same input. A
// test suite is one object; trajectories of unequal length are joined by concat, which pads with
// NaN, and NaN entries count as not measured. Every array is a Tensor, so a suite lives on any
// backend and device. Raises Error::wrong_input_in_constructor if none of u, x and y is given, an
// array has too many axes, a count does not fit (K_u, K_x, M, S), the realizations start from
// different states, t is negative, decreasing or not of length K, the sampling time does not match
// t, or from_points gets no points or too few outputs.
//
// Syntax:
//           Trajectory T(u, x, y);
//           Trajectory T(u, x, y, t);
//           Trajectory T(u, x, y, t, time_step);
//           Trajectory T(u, x, y, t, time_step, name);
//           Trajectory S = Trajectory::concat(parts);
//           Trajectory R = Trajectory::from_points(x_points);
//           Trajectory R = Trajectory::from_points(x_points, t);
//           Trajectory R = Trajectory::from_points(x_points, t, time_step);
//           Trajectory R = Trajectory::from_points(x_points, t, time_step, y_points);
//
// Inputs:
//           u - the nominal inputs (M, K_u, m) with K_u = K or K - 1, or one trajectory (K_u, m);
//             default: none
//           x - the states (M, S, K_x, n) with K_x = K or 1 (only the initial state), or one run
//             (K, n); default: none
//           y - the outputs (M, S, K, p), or one run (K, p); default: none
//           t - the time vector (K), nonnegative and increasing; optional, default: from time_step
//           time_step - the sampling time; optional, default: the mean step of t
//           name - the name of the trajectories, any string; optional, default: empty
//           parts - the trajectories to join, with one sampling time and the same dimensions
//           x_points - the states per time point, K tensors of equal shape (..., N, n)
//           y_points - the outputs per time point, K tensors (..., N, p); default: none
//
// Outputs:
//           T - the trajectories; at least one of u, x and y is given
//           S - the trajectories of all parts as one object, the shorter ones padded with NaN
//           R - the trajectories of the points: one per row and leading index, each with one
//             realization
//
// See also: cora/dynamics/linear_sys_dt/linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: global/classes/@trajectory/trajectory.m
// CORA.cpp: coracpp/global/trajectory

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

/// The data points of trajectories, one per row: the states x (N, n), the
/// successors x_next (N, n), the derivatives dx (N, n, by finite differences; empty unless asked)
/// and the inputs u (N, m; empty without inputs).
struct DataPoints {
    /// The states.
    Tensor x;
    /// The next states.
    Tensor x_next;
    /// The derivatives of the states.
    Tensor dx;
    /// The inputs (N, m); undefined, None in Python, without inputs.
    Tensor u;
};

/// Measured or simulated trajectories: times, states, inputs and outputs, batched.
class Trajectory {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::optional<Tensor> u_;         ///< the nominal inputs (M, K_u, m); none without inputs
    std::optional<Tensor> x_;         ///< the states (M, S, K_x, n)
    std::optional<Tensor> y_;         ///< the outputs (M, S, K, p)
    std::optional<Tensor> locations_; ///< the location of every point (M, K); none unless hybrid
    std::vector<double> t_;           ///< the time vector that the trajectories share (K)
    double time_step_ = 0;            ///< the sampling time; 0 if the times are not equidistant
    std::string name_;                ///< the name of the trajectories
    bool constant_ = true;            ///< whether every time step equals time_step
    int64_t M_ = 0;                   ///< the number of trajectories
    int64_t S_ = 0;                   ///< the realizations of each trajectory
    int64_t K_ = 0;                   ///< the number of time points

  public:
    // Construction --------------------------------------------------------------------------------

    /// The trajectories from the arrays above; a rank lower than stated means one trajectory
    /// (u (K_u, m)) or one trajectory and one realization (x and y (K, n)). The time vector t (K)
    /// or the sampling time gives the times; with both, the time step is checked against t.
    Trajectory(std::optional<Tensor> u, std::optional<Tensor> x, std::optional<Tensor> y,
               std::vector<double> t = {}, std::optional<double> time_step = std::nullopt,
               std::string name = "");


    // Basic ---------------------------------------------------------------------------------------

    /// The inputs (M, K_u, m), if there are any.
    const std::optional<Tensor> &u() const noexcept { return u_; }

    /// The states (M, S, K_x, n), if there are any.
    const std::optional<Tensor> &x() const noexcept { return x_; }

    /// The outputs (M, S, K, p), if there are any.
    const std::optional<Tensor> &y() const noexcept { return y_; }

    /// The times of the samples.
    const std::vector<double> &t() const noexcept { return t_; }
    /// The mean time step.
    double time_step() const noexcept { return time_step_; }

    /// The name of the trajectory.
    const std::string &name() const noexcept { return name_; }
    /// Whether every time step equals time_step.
    bool constant_time_step() const noexcept { return constant_; }

    /// The number M of trajectories.
    int64_t num_trajectories() const noexcept { return M_; }

    /// The number S of realizations of each trajectory.
    int64_t num_samples() const noexcept { return S_; }

    /// The number K of time points.
    int64_t num_steps() const noexcept { return K_; }

    /// The location of every point (M, K; -1 after a run stops) of a hybrid automaton's runs, if
    /// they were simulated.
    const std::optional<Tensor> &locations() const noexcept { return locations_; }
    /// The same runs with the locations of their points.
    Trajectory with_locations(Tensor locations) const {
        Trajectory T = *this;
        T.locations_ = std::move(locations);
        return T;
    }


    // Operations ----------------------------------------------------------------------------------

    /// The trajectories of all `parts` as one object, the shorter ones padded with NaN; the parts
    /// share the sampling time and the dimensions.
    static Trajectory concat(const std::vector<Trajectory> &parts);

    /// The pairs of successive states with their inputs; one realization
    /// per trajectory. derivatives: also the derivatives by central differences.
    DataPoints data_points(bool derivatives = true) const;

    /// The block that operator<< prints: the sizes, then u, x, y and the times.
    std::string display() const;

    /// The trajectories as data, for display and JSON.
    Record record() const;

    /// What `simulate` returns: the runs from the points x[k] (..., N, n) at time point k, one
    /// trajectory per start point (leading dimensions flattened, row-major). The times are t, or
    /// k * time_step; y[k] (..., N, p) are the outputs, if any.
    static Trajectory from_points(const std::vector<Tensor> &x, std::vector<double> t = {},
                                  std::optional<double> time_step = std::nullopt,
                                  const std::vector<Tensor> &y = {});

    /// The initial states (M, n): x at the first time point of the first realization.
    Tensor initial_state() const;

    /// The states of the first realization at time point k, one row per trajectory (M, n); the
    /// inverse of from_points for the states (and the outputs, if outputs).
    Tensor points_at(int64_t k, bool outputs = false) const;

    /// points_at at every time point of the states (of the outputs if `outputs`, which may have
    /// fewer), one tensor per time point.
    std::vector<Tensor> points(bool outputs = false) const;

    /// The trajectories resampled at the multiples of time_step (default: the mean step) by linear
    /// interpolation, extrapolated at the end; unchanged if the steps
    /// are uniform already.
    Trajectory uniform_time_step(std::optional<double> time_step = std::nullopt) const;
};

/// Prints the block of the trajectories (display), plain off a terminal.
std::ostream &operator<<(std::ostream &out, const Trajectory &traj);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
