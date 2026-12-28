// bind_vnnlib - the Python binding of the VNN-LIB reader
//
// cora.nn.vnnlib builds its Property from the result.
//
// Syntax:
//           P = cora._cora.parse_vnnlib(text, num_inputs, num_outputs)
//
// See also: cora/nn/vnnlib/vnnlib.h, bindings.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python binding.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/vnnlib/vnnlib.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::nn;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

py::object aux_A(const VnnLibPolytope &P) { return values(P.A); }

py::object aux_b(const VnnLibPolytope &P) { return values(P.b); }

py::object aux_lo(const VnnLibCase &c) { return values(c.lo); }

py::object aux_hi(const VnnLibCase &c) { return values(c.hi); }

/// `parse_vnnlib` for Python.
VnnLibProperty aux_parse(const std::string &text, std::optional<int64_t> num_inputs,
                         std::optional<int64_t> num_outputs) {
    return parse_vnnlib(text, num_inputs, num_outputs);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_vnnlib(py::module_ &m) {
    py::class_<VnnLibPolytope>(m, "VnnLibPolytope", docs::VnnLibPolytope)
        .def_property_readonly("A", &aux_A, docs::VnnLibPolytope_A)
        .def_property_readonly("b", &aux_b, docs::VnnLibPolytope_b);
    py::class_<VnnLibRelation>(m, "VnnLibRelation", docs::VnnLibRelation)
        .def_readonly("a", &VnnLibRelation::a, docs::VnnLibRelation_a)
        .def_readonly("c", &VnnLibRelation::c, docs::VnnLibRelation_c);
    py::class_<VnnLibCase>(m, "VnnLibCase", docs::VnnLibCase)
        .def_property_readonly("lo", &aux_lo, docs::VnnLibCase_lo)
        .def_property_readonly("hi", &aux_hi, docs::VnnLibCase_hi)
        .def_readonly("polytopes", &VnnLibCase::polytopes, docs::VnnLibCase_polytopes)
        .def_readonly("relations", &VnnLibCase::relations, docs::VnnLibCase_relations);
    py::class_<VnnLibVariable>(m, "VnnLibVariable", docs::VnnLibVariable)
        .def_readonly("name", &VnnLibVariable::name, docs::VnnLibVariable_name)
        .def_readonly("shape", &VnnLibVariable::shape, docs::VnnLibVariable_shape)
        .def_readonly("offset", &VnnLibVariable::offset, docs::VnnLibVariable_offset);
    py::class_<VnnLibNetwork>(m, "VnnLibNetwork", docs::VnnLibNetwork)
        .def_readonly("name", &VnnLibNetwork::name, docs::VnnLibNetwork_name)
        .def_readonly("inputs", &VnnLibNetwork::inputs, docs::VnnLibNetwork_inputs)
        .def_readonly("outputs", &VnnLibNetwork::outputs, docs::VnnLibNetwork_outputs)
        .def_readonly("equal_to", &VnnLibNetwork::equal_to, docs::VnnLibNetwork_equal_to)
        .def_readonly("isomorphic_to", &VnnLibNetwork::isomorphic_to,
                      docs::VnnLibNetwork_isomorphic_to);
    py::class_<VnnLibProperty>(m, "VnnLibProperty", docs::VnnLibProperty)
        .def_readonly("version", &VnnLibProperty::version, docs::VnnLibProperty_version)
        .def_readonly("num_inputs", &VnnLibProperty::num_inputs, docs::VnnLibProperty_num_inputs)
        .def_readonly("num_outputs", &VnnLibProperty::num_outputs, docs::VnnLibProperty_num_outputs)
        .def_readonly("cases", &VnnLibProperty::cases, docs::VnnLibProperty_cases)
        .def_readonly("networks", &VnnLibProperty::networks, docs::VnnLibProperty_networks)
        .def("specifications", &VnnLibProperty::specifications, py::arg("k") = 0,
             docs::VnnLibProperty_specifications);
    m.def("parse_vnnlib", &aux_parse, py::arg("text"), py::arg("num_inputs") = py::none(),
          py::arg("num_outputs") = py::none(), docs::parse_vnnlib);
    m.def("vnnlib2cora", &vnnlib2cora, py::arg("file"), docs::vnnlib2cora);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
