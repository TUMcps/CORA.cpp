// spaceex - models in the XML format of SpaceEx, read as systems and written
//
// SpaceEx keeps a model as a network of hybrid automata in an xml file, and the initial states,
// the forbidden states and the time horizon in a cfg file. spaceex2cora returns the finished
// system: a LinearSys or NonlinearSys if there is one location without transitions, a
// HybridAutomaton for one component (also for x' = A x + B u + c, whose c a Location holds), a
// ParallelHybridAutomaton for several; the names of the file stand beside it. cora2spaceex writes
// any of them.
//
// Syntax:
//           SpaceExModel model = spaceex2cora("bball.xml");
//           SpaceExModel model = spaceex2cora("bball.xml", true, "system", "bball.cfg");
//           cora2spaceex(system, "model.xml");
//
// See also: cora/dynamics/hybrid_automaton/hybrid_automaton.h, ParallelHybridAutomaton
//
// References:
//    [1] G. Frehse. "An introduction to SpaceEx v0.8", 2010.
//    [2] A. Donze, G. Frehse. "Modular, hierarchical models of control systems in SpaceEx",
//        ECC 2013.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Maximilian Perschl
// CORA: converter/spaceex2cora/spaceex2cora.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::dynamics {

/// The systems that a SpaceEx model describes.
using SpaceExSystem =
    std::variant<LinearSys, NonlinearSys, HybridAutomaton, ParallelHybridAutomaton>;

/// The names that a SpaceEx file gives to the parts of one component.
struct SpaceExComponent {
    /// The path of the component in the network, "system.ball".
    std::string name;
    /// The names of its states, in the order of the state vector.
    std::vector<std::string> states = {};
    /// The names of its inputs, in the order of the input vector.
    std::vector<std::string> inputs = {};
    /// The names of its outputs, in the order of the output vector.
    std::vector<std::string> outputs = {};
    /// The names of its locations, in their order.
    std::vector<std::string> locations = {};
};

/// A SpaceEx model as CORA.cpp's objects: the system, the names of the file and the contents of the
/// cfg file.
struct SpaceExModel {
    /// The name of the model.
    std::string name;
    /// The system, complete by itself but for `output`. A linear one with an offset c is an
    /// automaton of one location. Its sets, runs and checks are those of the states x, as are
    /// `specs`.
    SpaceExSystem system;
    /// The outputs y = g(x, u) of a LinearSys or NonlinearSys, on the variables x and then u, which
    /// `system` does not compute (it has no C); the locations of an automaton hold theirs.
    std::vector<tensor::Expr> output = {};
    /// The names of the states of the whole system.
    std::vector<std::string> states = {};
    /// The names of the inputs of the whole system.
    std::vector<std::string> inputs = {};
    /// The names of each component.
    std::vector<SpaceExComponent> components = {};

    /// The initial states (n) of the cfg file.
    std::optional<sets::Interval> initial_set = std::nullopt;
    /// The inputs (m) of the cfg file; none without inputs.
    std::optional<sets::Interval> input_set = std::nullopt;
    /// The initial location of each component (0-based), empty if the cfg file names none.
    std::vector<int64_t> start_locations = {};
    /// The forbidden states x (never outputs): one unsafe set per alternative, with its locations.
    std::vector<HybridSpecification> specs = {};
    /// The time horizon.
    std::optional<double> t_final = std::nullopt;
    /// The sampling time.
    std::optional<double> sampling_time = std::nullopt;
};

/// The model of a SpaceEx file: the component `root_id` (default: that of the cfg file, else the
/// last one) as parallel automata, or with parallel = false as one flat automaton (their product).
/// In a location without an invariant a run may stay, as in SpaceEx; with urgent = true its jumps
/// happen as soon as their guards hold, as in CORA.
SpaceExModel spaceex2cora(const std::string &xml_file, bool parallel = true,
                          const std::string &root_id = "", const std::string &cfg_file = "",
                          const std::string &name = "", bool urgent = false);

/// Writes a system as a SpaceEx file with the variables x1, x2, ..., u1, u2, ... and y1, y2, ...
void cora2spaceex(const SpaceExSystem &system, const std::string &xml_file);

/// Writes a model, with its names and its outputs.
void cora2spaceex(const SpaceExModel &model, const std::string &xml_file);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
