// bind_traffic - the Python binding of the modes of vehicles on a road
//
// Arrays are numpy arrays; the start of a chain is given as to MarkovChain.simulate.
//
// Syntax:
//           L = cora.dynamics.speed_restriction(states, inputs, step, profile)
//           P = cora.dynamics.road_crossing(chain, interaction, initial_probability,
//                                           initial_inputs, steps, segment, probability)
//
// See also: cora/dynamics/markov_chain/traffic.h, bindings.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python binding.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <pybind11/functional.h>

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tensor of an array, none for None.
std::optional<Tensor> aux_optional(const py::object &o, const char *what) {
    return o.is_none() ? std::optional<Tensor>() : std::optional<Tensor>(tensor_of(o, what));
}

/// The tensors of a list of arrays.
std::vector<Tensor> aux_tensors(const py::object &list, const char *what) {
    std::vector<Tensor> out;
    for (const py::handle &p : py::cast<py::list>(list)) {
        out.push_back(tensor_of(py::reinterpret_borrow<py::object>(p), what));
    }
    return out;
}

/// The problem of the keyword arguments of the start.
MarkovProblem aux_problem(const py::object &p, const py::object &inputs, int64_t steps,
                          const py::object &free, const py::object &limits, double gamma) {
    return {.initial_probability = tensor_of(p, "initial_probability"),
            .initial_inputs = tensor_of(inputs, "initial_inputs"),
            .free_inputs = aux_optional(free, "free_inputs"),
            .input_limits = aux_optional(limits, "input_limits"),
            .gamma = gamma,
            .steps = steps};
}

/// `speed_restriction` for Python.
py::object aux_speed(const Partition &states, const Partition &inputs, double step,
                     const SpeedProfile &profile, const std::vector<double> &decelerations,
                     const std::vector<double> &weights, bool bicycle) {
    return values(
        speed_restriction(states, inputs, step, profile, {decelerations, weights, bicycle}));
}

/// `interaction_limits` for Python.
py::object aux_limits(const py::object &interaction, const py::object &other, int64_t steps) {
    return values(interaction_limits(matrix_of(interaction, "interaction"),
                                     aux_tensors(other, "other"), steps));
}

/// `road_crossing` for Python.
MarkovDistributions aux_crossing(const MarkovChain &chain, const py::object &interaction,
                                 const py::object &p, const py::object &inputs, int64_t steps,
                                 int64_t segment, const std::vector<double> &probability,
                                 int64_t segments_before, const py::object &other,
                                 const py::object &free, const py::object &limits, double gamma) {
    CrossingOptions options{segment, probability, segments_before};
    if (!other.is_none()) {
        options.other = aux_tensors(other, "other");
    }
    return road_crossing(chain, aux_problem(p, inputs, steps, free, limits, gamma),
                         matrix_of(interaction, "interaction"), options);
}

/// `lane_change` for Python.
LaneChange aux_lane(const MarkovChain &chain, const py::object &interaction, const py::object &p,
                    const py::object &inputs, int64_t steps, const py::object &left,
                    const py::object &right, const py::object &behind,
                    const LaneChangeOptions &options, const py::object &free,
                    const py::object &limits, double gamma) {
    const LaneChangeTraffic others{aux_tensors(left, "left"), aux_tensors(right, "right"),
                                   aux_tensors(behind, "behind")};
    return lane_change(chain, aux_problem(p, inputs, steps, free, limits, gamma),
                       matrix_of(interaction, "interaction"), others, options);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_traffic(py::module_ &m) {
    const SpeedLimitOptions speed;
    m.def("constant_profile", &constant_profile, py::arg("velocity"), docs::constant_profile);
    m.def("curve_profile", &curve_profile, py::arg("speed_limit"), py::arg("radius"),
          py::arg("start"), py::arg("end"), docs::curve_profile);
    m.def("brake_profile", &brake_profile, py::arg("initial_speed"), docs::brake_profile);
    m.def("speed_restriction", &aux_speed, py::arg("states"), py::arg("inputs"), py::arg("step"),
          py::arg("profile"), py::arg("decelerations") = speed.decelerations,
          py::arg("weights") = speed.weights, py::arg("bicycle") = false, docs::speed_restriction);
    m.def("interaction_limits", &aux_limits, py::arg("interaction"), py::arg("other"),
          py::arg("steps"), docs::interaction_limits);
    m.def("road_crossing", &aux_crossing, py::arg("chain"), py::arg("interaction"),
          py::arg("initial_probability"), py::arg("initial_inputs"), py::arg("steps"),
          py::arg("segment"), py::arg("probability"), py::arg("segments_before") = 7,
          py::arg("other") = py::none(), py::arg("free_inputs") = py::none(),
          py::arg("input_limits") = py::none(), py::arg("gamma") = 0.2, docs::road_crossing);

    using O = LaneChangeOptions;
    py::class_<O>(m, "LaneChangeOptions", docs::LaneChangeOptions)
        .def(py::init<>(), docs::LaneChangeOptions)
        .def_readwrite("front_weights", &O::front_weights, docs::LaneChangeOptions_front_weights)
        .def_readwrite("behind_weights", &O::behind_weights, docs::LaneChangeOptions_behind_weights)
        .def_readwrite("rate", &O::rate, docs::LaneChangeOptions_rate)
        .def_readwrite("duration", &O::duration, docs::LaneChangeOptions_duration)
        .def_readwrite("step", &O::step, docs::LaneChangeOptions_step);
    py::class_<LaneChange>(m, "LaneChange", docs::LaneChange)
        .def_readonly("left", &LaneChange::left, docs::LaneChange_left)
        .def_readonly("right", &LaneChange::right, docs::LaneChange_right)
        .def_readonly("probability", &LaneChange::probability, docs::LaneChange_probability)
        .def_property_readonly(
            "stage", [](const LaneChange &C) { return values(C.stage); }, docs::LaneChange_stage);
    m.def("lane_change", &aux_lane, py::arg("chain"), py::arg("interaction"),
          py::arg("initial_probability"), py::arg("initial_inputs"), py::arg("steps"),
          py::arg("left"), py::arg("right"), py::arg("behind"), py::arg("options") = O{},
          py::arg("free_inputs") = py::none(), py::arg("input_limits") = py::none(),
          py::arg("gamma") = 0.2, docs::lane_change);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
