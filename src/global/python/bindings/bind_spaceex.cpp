// bind_spaceex - the Python binding of the converter of SpaceEx models
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The system of a Python argument.
SpaceExSystem aux_system(const py::object &system) {
    if (py::isinstance<LinearSys>(system)) {
        return system.cast<LinearSys>();
    }
    if (py::isinstance<NonlinearSys>(system)) {
        return system.cast<NonlinearSys>();
    }
    if (py::isinstance<HybridAutomaton>(system)) {
        return system.cast<HybridAutomaton>();
    }
    if (py::isinstance<ParallelHybridAutomaton>(system)) {
        return system.cast<ParallelHybridAutomaton>();
    }
    CORA_FAIL(Error::wrong_value, "a SpaceEx model holds a LinearSys, a NonlinearSys, a "
                                  "HybridAutomaton or a ParallelHybridAutomaton");
}

/// The system of a model as the Python object of its class.
py::object aux_system_of(const SpaceExModel &model) {
    return std::visit([](const auto &system) { return py::cast(system); }, model.system);
}

/// The names of a component from Python arguments.
SpaceExComponent aux_component(std::string name, std::vector<std::string> states,
                               std::vector<std::string> inputs, std::vector<std::string> outputs,
                               std::vector<std::string> locations) {
    return {std::move(name), std::move(states), std::move(inputs), std::move(outputs),
            std::move(locations)};
}

/// Writes a model.
void aux_write_model(const SpaceExModel &model, const std::string &xml_file) {
    cora2spaceex(model, xml_file);
}

/// Writes a system without names.
void aux_write_system(const py::object &system, const std::string &xml_file) {
    cora2spaceex(aux_system(system), xml_file);
}

/// A SpaceExModel from Python arguments: a system with its names.
SpaceExModel aux_model(const py::object &system, std::string name, const py::object &c,
                       std::vector<tensor::Expr> output, std::vector<std::string> states,
                       std::vector<std::string> inputs, std::vector<SpaceExComponent> components) {
    SpaceExModel out{.name = std::move(name), .system = aux_system(system)};
    out.c = c.is_none() ? std::nullopt : std::optional<Tensor>(point_of(c, "c"));
    out.output = std::move(output);
    out.states = std::move(states);
    out.inputs = std::move(inputs);
    out.components = std::move(components);
    return out;
}

/// The offset c of a model as an array, or None.
py::object aux_offset(const SpaceExModel &model) {
    return model.c ? py::object(values(*model.c)) : py::object(py::none());
}

/// The forbidden states as reach takes them: pairs of a specification and its locations.
py::list aux_specs(const SpaceExModel &model) {
    py::list out;
    for (const HybridSpecification &s : model.specs) {
        out.append(py::make_tuple(s.spec, s.locations));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The model of a SpaceEx file and the functions that read and write one.
void bind_spaceex(py::module_ &m) {
    // SpaceExComponent ----------------------------------------------------------------------------

    py::class_<SpaceExComponent>(m, "SpaceExComponent", docs::SpaceExComponent)
        .def(py::init(&aux_component), py::arg("name"),
             py::arg("states") = std::vector<std::string>{},
             py::arg("inputs") = std::vector<std::string>{},
             py::arg("outputs") = std::vector<std::string>{},
             py::arg("locations") = std::vector<std::string>{}, docs::SpaceExComponent)
        .def_readonly("name", &SpaceExComponent::name, docs::SpaceExComponent_name)
        .def_readonly("states", &SpaceExComponent::states, docs::SpaceExComponent_states)
        .def_readonly("inputs", &SpaceExComponent::inputs, docs::SpaceExComponent_inputs)
        .def_readonly("outputs", &SpaceExComponent::outputs, docs::SpaceExComponent_outputs)
        .def_readonly("locations", &SpaceExComponent::locations, docs::SpaceExComponent_locations);


    // SpaceExModel --------------------------------------------------------------------------------

    py::class_<SpaceExModel>(m, "SpaceExModel", docs::SpaceExModel)
        .def(py::init(&aux_model), py::arg("system"), py::arg("name") = "model",
             py::arg("c") = py::none(), py::arg("output") = std::vector<tensor::Expr>{},
             py::arg("states") = std::vector<std::string>{},
             py::arg("inputs") = std::vector<std::string>{},
             py::arg("components") = std::vector<SpaceExComponent>{}, docs::SpaceExModel)
        .def_readonly("name", &SpaceExModel::name, docs::SpaceExModel_name)
        .def_property_readonly("system", &aux_system_of, docs::SpaceExModel_system)
        .def_property_readonly("c", &aux_offset, docs::SpaceExModel_c)
        .def_readonly("output", &SpaceExModel::output, docs::SpaceExModel_output)
        .def_readonly("states", &SpaceExModel::states, docs::SpaceExModel_states)
        .def_readonly("inputs", &SpaceExModel::inputs, docs::SpaceExModel_inputs)
        .def_readonly("components", &SpaceExModel::components, docs::SpaceExModel_components)
        .def_readonly("initial_set", &SpaceExModel::initial_set, docs::SpaceExModel_initial_set)
        .def_readonly("input_set", &SpaceExModel::input_set, docs::SpaceExModel_input_set)
        .def_readonly("start_locations", &SpaceExModel::start_locations,
                      docs::SpaceExModel_start_locations)
        .def_property_readonly("specs", &aux_specs, docs::SpaceExModel_specs)
        .def_readonly("t_final", &SpaceExModel::t_final, docs::SpaceExModel_t_final)
        .def_readonly("sampling_time", &SpaceExModel::sampling_time,
                      docs::SpaceExModel_sampling_time);


    // The files -----------------------------------------------------------------------------------

    m.def("spaceex2cora", &spaceex2cora, py::arg("xml_file"), py::arg("parallel") = true,
          py::arg("root_id") = "", py::arg("cfg_file") = "", py::arg("name") = "",
          docs::spaceex2cora);
    m.def("cora2spaceex", &aux_write_model, py::arg("model"), py::arg("xml_file"),
          docs::cora2spaceex_SpaceExModel_string);
    m.def("cora2spaceex", &aux_write_system, py::arg("system"), py::arg("xml_file"),
          docs::cora2spaceex_SpaceExSystem_string);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
