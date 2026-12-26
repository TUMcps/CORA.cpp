// priv - the private functions of linear_sys, as CORA's @linearSys/private
//
// Not for callers of the class: reach uses them.
//
// Syntax:
//           priv_num_steps(t_final, time_step);
//           H = priv_enclose(X, Y);
//
// See also: linear_sys.h, reach.cpp

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The number of steps of size time_step that cover t_final; a slack keeps 0.3 / 0.1 at 3. Raises
/// for more steps than an int counts.
inline int priv_num_steps(double t_final, double time_step) {
    const double count = std::ceil(t_final / time_step - numerics::kStepCount);
    // past an int the conversion wraps: a run of no step, whose sets would prove any safe set
    if (!(count < 2147483647.0)) {
        CORA_FAIL(Error::wrong_value,
                  "the steps of " + std::to_string(t_final) + " are more than an int counts");
    }
    return static_cast<int>(count);
}

/// The time grid of a simulation: `steps` output steps of `output_step`, each cut into `substeps`
/// integration steps of `h`.
struct SimulationGrid {
    int steps;          ///< the number of output steps
    int substeps;       ///< the integration steps per output step
    double h;           ///< the size of an integration step
    double output_step; ///< the distance of the output points
};

/// The grid of a simulation over t_final: the multiples of time_step, each cut into steps of at
/// most max_step; with time_step = 0 (dense output), equal steps of at most max_step ending at
/// t_final.
inline SimulationGrid priv_simulation_grid(double t_final, double time_step, double max_step) {
    if (time_step > 0) {
        // at least one: a max_step far above time_step still takes the step
        const int substeps = std::max(1, priv_num_steps(time_step, max_step));
        return {priv_num_steps(t_final, time_step), substeps, time_step / substeps, time_step};
    }
    const int steps = std::max(1, priv_num_steps(t_final, max_step));
    return {steps, 1, t_final / steps, t_final / steps};
}

/// The weight (i^(-i/(i-1)) - i^(-1/(i-1))) dt^i / i! of the i-th Taylor term in a correction
/// matrix, given dt_over_fac = dt^i / i!; it is negative.
inline double priv_extremal_weight(int i, double dt_over_fac) {
    return (std::pow(i, -double(i) / (i - 1)) - std::pow(i, -1.0 / (i - 1))) * dt_over_fac;
}

/// The zonotope with center 0 and the generators diag(radius): the box [-radius, radius].
inline sets::Zonotope priv_box(const Tensor &radius) {
    return {radius.zeros_like().squeeze(-1), radius.diag()};
}

/// The enclosure of the zonotope X and its image Y: their linear combination (CORA's enclose).
inline sets::Zonotope priv_enclose(const sets::Zonotope &X, const sets::Zonotope &Y) {
    return X.linear_combination(Y);
}

/// The enclosure of the polynomial zonotope X and its image Y (CORA's enclose).
inline sets::PolyZonotope priv_enclose(const sets::PolyZonotope &X, const sets::PolyZonotope &Y) {
    return X.enclose(Y);
}

/// Whether M is a square matrix equal to the identity (exact comparison).
bool priv_is_identity(const Tensor &M);

/// The sets of alg::Inner at 0, dt, ..., steps dt: each the one before mapped by e_at, plus TBU
/// (none: no input), reduced by reduce_under_approx(technique, order).
std::vector<sets::Zonotope> priv_inner_time_points(const sets::Zonotope &X0, const Tensor &e_at,
                                                   const std::optional<sets::Zonotope> &TBU,
                                                   int64_t steps, const std::string &technique,
                                                   double order);

/// The steps of "standard" with inputs one at a time, without the rounding errors, for callers that
/// stop early (a location of a hybrid automaton stops once its sets leave the invariant).
class StandardSteps {
  public:
    StandardSteps(const sets::Zonotope &X0, const Tensor &e_adt, const sets::Interval &F,
                  const InputSolution &in, int zonotope_order);

    /// The set at the start of the next step (X0 before the first).
    const sets::Zonotope &time_point() const noexcept { return time_point_; }

    /// Advances one step; returns the enclosure of the step, time_point() is then its end.
    sets::Zonotope next();

  private:
    Tensor e_adt_;
    sets::Interval F_;
    InputSolution in_;
    int zonotope_order_, k_ = 0;
    sets::Zonotope Htp_, Hti_, PUnext_, PU_, time_point_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
