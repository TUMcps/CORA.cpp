// dynamics - the abstract system: what every dynamic system offers
//
// Every system class derives from Dynamics, directly (a plant controlled by a network) or through
// ContDynamics (continuous time: a vector field x' = f(x, u)) or DiscDynamics (discrete time: a
// sampling time). Code that needs only what the base offers (a hybrid automaton, a plot, a
// benchmark) takes any system. An operation has a public, non-virtual entry point here that checks
// its input once (InputChecks, an aux_check_inputs helper) and calls the class's protected
// `<operation>_impl`, which checks nothing: simulate and simulate_impl. The reachable sets are not
// virtual: reach is a template over the set class and takes the algorithms of its own class.
//
// See also: dynamics/dynamics/cont_dynamics.h, dynamics/linear_sys/linear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@contDynamics/contDynamics.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>

namespace cora::dynamics {
// The base of every system ------------------------------------------------------------------------

/// A dynamic system with n states, m inputs and p outputs, and a name.
class Dynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::string name_; ///< the name of the system, by default that of its class

  public:
    /// Destroys the system, through a pointer to the base too.
    virtual ~Dynamics() = default;


    // Basic ---------------------------------------------------------------------------------------

    /// The name of the system, by default the name of its class ("LinearSys").
    const std::string &name() const noexcept { return name_; }

    /// Renames the system.
    void set_name(std::string name) { name_ = std::move(name); }

    /// The number n of states.
    int64_t dim() const { return dim_impl(); }

    /// The number m of inputs (0 for an autonomous system).
    int64_t input_dim() const { return input_dim_impl(); }

    /// The number p of outputs.
    int64_t output_dim() const { return output_dim_impl(); }

    /// The fields of the system: what display, to_json and print show (display.h).
    Record record() const { return record_impl(); }


    // Operations ----------------------------------------------------------------------------------

    /// The block of the system as text: its class, a summary and its fields, what
    /// `std::cout << sys` prints (display.h).
    std::string display() const;


    // Simulation ----------------------------------------------------------------------------------

    /// The trajectories from the rows of problem.initial_state under problem.input over the
    /// horizon t_final, by the default algorithm of the class; the entry points of a class take
    /// the algorithm and the further options.
    Trajectory simulate(const SimulationProblem &problem) const;

  protected:
    // Implementation of Dynamics ------------------------------------------------------------------

    explicit Dynamics(std::string name) : name_(std::move(name)) {}
    Dynamics(const Dynamics &) = default;
    Dynamics(Dynamics &&) noexcept = default;
    Dynamics &operator=(const Dynamics &) = default;
    Dynamics &operator=(Dynamics &&) noexcept = default;

    // The unchecked implementations: the inputs are valid.
    virtual int64_t dim_impl() const = 0;
    virtual int64_t input_dim_impl() const = 0;
    virtual int64_t output_dim_impl() const = 0;
    virtual Trajectory simulate_impl(const SimulationProblem &problem) const = 0;
    /// The class, the summary and the fields of the system.
    virtual Record record_impl() const = 0;
    /// The summary of a record: "3 states, 1 input, 3 outputs".
    std::string dims_summary() const {
        return counted(dim(), "state") + ", " + counted(input_dim(), "input") + ", " +
               counted(output_dim(), "output");
    }
};

/// Prints the block of the system (its JSON object with OutputFormat::json).
std::ostream &operator<<(std::ostream &out, const Dynamics &sys);


// Continuous time ---------------------------------------------------------------------------------

/// A system x' = f(x, u) in continuous time.
class ContDynamics : public Dynamics {
  public:
    // Basic ---------------------------------------------------------------------------------------

    /// f at the rows of x (N, n) and u (N, m) or one vector (m) (none: no inputs): (N, n); a
    /// vector x (n) gives f (n). Error::not_supported for a system without a single f.
    Tensor dynamics(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;


    // Operations ----------------------------------------------------------------------------------

    /// The state after the time tau from x (n) under the constant input u (m) and the constant
    /// offset of the vector field (n; undefined: none): exact for a linear system, else one step
    /// of the classical Runge-Kutta method.
    Tensor flow(const Tensor &x, const std::optional<Tensor> &u, double tau,
                const Tensor &offset = Tensor()) const;

  protected:
    // Implementation of ContDynamics --------------------------------------------------------------

    explicit ContDynamics(std::string name) : Dynamics(std::move(name)) {}

    virtual Tensor dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const = 0;

    /// One Runge-Kutta step of x' = f(x, u) + offset, which a class with a closed form overrides.
    virtual Tensor flow_impl(const Tensor &x, const std::optional<Tensor> &u, double tau,
                             const Tensor &offset) const;
};


// Discrete time -----------------------------------------------------------------------------------

/// A system x(k+1) = f(x(k), u(k)) in discrete time, sampled every time_step.
class DiscDynamics : public Dynamics {
  private:
    // Data ----------------------------------------------------------------------------------------

    double time_step_; ///< the sampling time

  public:
    // Basic ---------------------------------------------------------------------------------------

    /// The sampling time of the system.
    double time_step() const noexcept { return time_step_; }

  protected:
    // Implementation of DiscDynamics --------------------------------------------------------------

    DiscDynamics(std::string name, double time_step)
        : Dynamics(std::move(name)), time_step_(time_step) {}
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
