// priv_sound_flow - the proven steps of a stay in a location, member by member of a bundle
//
// The windows of a stay from the time 0 to a horizon H: a full step from k dt to (k + 1) dt (the
// times are products, no running sum), and a shorter last step where less than one is left. Every
// member of the start bundle takes the step on its own; the window is the bundle of their sets. A
// linear flow takes the sound zonotope step with every rounding error, a nonlinear one the
// linearization with the error loop in closed form.
//
// Syntax:
//           std::unique_ptr<SoundFlow> flow = priv_sound_linear_flow(A, V, order, curvature, w);
//           std::unique_ptr<SoundFlow> flow = priv_sound_nonlinear_flow(sys, U, alg);
//           priv_sound_stay(*flow, X0, dt, H, on_window);
//
// See also: priv_sound_visit, priv_verify_zonotope_step, priv_lin_reach

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA steps a stay on one grid of the whole run
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/FlowTubeFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/linear_sys/private/priv_growth_weight.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// The set over a step and at its end, with the times of the step in the stay.
struct FloatWindow {
    FloatBundle set, stop;
    double start_time = 0, stop_time = 0;
};

/// The steps of one flow; the enclosures of a step size are kept for the next stay.
class SoundFlow {
  public:
    SoundFlow() = default;
    SoundFlow(const SoundFlow &) = delete;
    SoundFlow &operator=(const SoundFlow &) = delete;
    SoundFlow(SoundFlow &&) = delete;
    SoundFlow &operator=(SoundFlow &&) = delete;
    virtual ~SoundFlow() = default;

    /// Starts a stay from the bundle.
    virtual void start(const FloatBundle &X0) = 0;

    /// The step of length h from the state; raises an Error where it has no enclosure.
    virtual FloatWindow step(double h) = 0;

    /// The weight that carries the errors of a linear flow, if there is one.
    virtual const std::optional<GrowthWeight> &weight() const = 0;
};

/// The flow x' = A x + v, v in V: the steps of priv_verify_zonotope_step, the varying input reduced
/// to the order, the errors carried in the weight too.
std::unique_ptr<SoundFlow> priv_sound_linear_flow(const Tensor &A, const FloatZono &V, int order,
                                                  alg::Curvature curvature,
                                                  std::optional<GrowthWeight> weight);

/// The flow x' = f(x, u), u in U: the steps of priv_lin_reach with the options (error_bound loop,
/// linear_step closed_form) on the backend of `like`, both sets reduced to the order. The system
/// must outlive the flow.
std::unique_ptr<SoundFlow> priv_sound_nonlinear_flow(const NonlinearSys &sys,
                                                     const std::optional<sets::Zonotope> &U,
                                                     const alg::Linearization &alg,
                                                     const Tensor &like);

/// The windows of the stay from X0 up to H, handed on one by one until one is refused (false); one
/// window at the time 0 where no time is left.
void priv_sound_stay(SoundFlow &flow, const FloatBundle &X0, double dt, double H,
                     const std::function<bool(FloatWindow)> &on_window);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
