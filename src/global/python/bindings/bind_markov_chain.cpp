// bind_markov_chain - the Python binding of Markov chains
//
// The transition matrices are dense arrays in Python.
//
// Syntax:
//           chain = cora.dynamics.MarkovChain(field)
//
// See also: cora/dynamics/markov_chain/markov_chain.h, bindings.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python binding.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The arrays of the tensors.
py::list aux_arrays(const std::vector<Tensor> &tensors) {
    py::list out;
    for (const Tensor &t : tensors) {
        out.append(values(t));
    }
    return out;
}

/// The sparse matrices of Python arrays.
std::vector<SparseMatrix> aux_matrices(const py::list &arrays) {
    std::vector<SparseMatrix> out;
    for (const py::handle &M : arrays) {
        out.push_back(SparseMatrix::from_dense(
            matrix_of(py::reinterpret_borrow<py::object>(M), "a transition matrix")));
    }
    return out;
}

/// A MarkovChain from Python: with or without the matrices.
MarkovChain aux_from_args(const Partition &field, const py::object &T, const py::object &OT) {
    if (T.is_none() && OT.is_none()) {
        return MarkovChain(field);
    }
    return {field, aux_matrices(T), aux_matrices(OT)};
}

/// MarkovChain `simulate` for Python.
auto aux_simulate(const MarkovChain &chain, const py::object &p, const py::object &inputs,
                  int64_t steps, const py::object &free, const py::object &limits, double gamma) {
    const auto optional = [](const py::object &o, const char *what) {
        return o.is_none() ? std::optional<Tensor>() : std::optional<Tensor>(tensor_of(o, what));
    };
    return chain.simulate({.initial_probability = tensor_of(p, "initial_probability"),
                           .initial_inputs = tensor_of(inputs, "initial_inputs"),
                           .free_inputs = optional(free, "free_inputs"),
                           .input_limits = optional(limits, "input_limits"),
                           .gamma = gamma,
                           .steps = steps});
}

/// MarkovChain `build` for Python.
void aux_build(MarkovChain &chain, const py::object &ends, const py::object &during, int64_t input,
               int64_t cell) {
    chain.build(matrix_of(ends, "ends"), matrix_of(during, "during"), input, cell);
}

/// MarkovChain `build4road` for Python.
void aux_build4road(MarkovChain &chain, const py::object &ends, const py::object &during,
                    int64_t input, int64_t cell) {
    chain.build4road(matrix_of(ends, "ends"), matrix_of(during, "during"), input, cell);
}

/// MarkovChain `initial_probability` for Python.
auto aux_initial_probability(const MarkovChain &chain, const sets::ContSet &S) {
    return values(chain.initial_probability(S));
}

/// MarkovChain `marginal` for Python.
auto aux_marginal(const MarkovChain &chain, const py::object &p, int64_t dim) {
    return values(chain.marginal(tensor_of(p, "p"), dim));
}

/// MarkovChain `follow` for Python.
auto aux_follow(const MarkovChain &chain, const py::object &points, const py::object &radius,
                const std::vector<int64_t> &inputs) {
    return chain.follow(matrix_of(points, "points"), tensor_of(radius, "radius"), inputs);
}

/// The probabilities of a call, one array or a list of them.
std::vector<Tensor> aux_probabilities(const py::object &p) {
    std::vector<Tensor> out;
    if (!py::isinstance<py::list>(p)) {
        return {tensor_of(p, "p")};
    }
    for (const py::handle &q : py::cast<py::list>(p)) {
        out.push_back(tensor_of(py::reinterpret_borrow<py::object>(q), "p"));
    }
    return out;
}

/// MarkovChain `mean_along` for Python.
auto aux_mean_along(const MarkovChain &chain, const py::object &p, int64_t of, int64_t along) {
    return values(chain.mean_along(aux_probabilities(p), of, along));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_markov_chain(py::module_ &m) {
    // Results -------------------------------------------------------------------------------------

    py::class_<MarkovDistributions>(m, "MarkovDistributions", docs::MarkovDistributions)
        .def_property_readonly(
            "time_point", [](const MarkovDistributions &P) { return aux_arrays(P.time_point); },
            docs::MarkovDistributions_time_point)
        .def_property_readonly(
            "time_interval",
            [](const MarkovDistributions &P) { return aux_arrays(P.time_interval); },
            docs::MarkovDistributions_time_interval);
    py::class_<JointChain>(m, "JointChain", docs::JointChain)
        .def_property_readonly(
            "T", [](const JointChain &J) { return matrix(J.T.dense()); }, docs::JointChain_T)
        .def_property_readonly(
            "OT", [](const JointChain &J) { return matrix(J.OT.dense()); }, docs::JointChain_OT)
        .def_property_readonly(
            "gamma", [](const JointChain &J) { return matrix(J.gamma.dense()); },
            docs::JointChain_gamma)
        .def_property_readonly(
            "projection", [](const JointChain &J) { return matrix(J.projection.dense()); },
            docs::JointChain_projection);


    // Construction --------------------------------------------------------------------------------

    py::class_<MarkovChain> cls(m, "MarkovChain", docs::MarkovChain);
    cls.def(py::init(&aux_from_args), py::arg("field"), py::arg("T") = py::none(),
            py::arg("OT") = py::none(),
            docs::MarkovChain_MarkovChain_Partition_vectorSparseMatrix_vectorSparseMatrix);
    def_display(cls);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("field", &MarkovChain::field, docs::MarkovChain_field)
        .def_property_readonly("nr_of_states", &MarkovChain::nr_of_states,
                               docs::MarkovChain_nr_of_states)
        .def_property_readonly("nr_of_inputs", &MarkovChain::nr_of_inputs,
                               docs::MarkovChain_nr_of_inputs)
        .def(
            "T", [](const MarkovChain &c, int64_t input) { return matrix(c.T(input).dense()); },
            py::arg("input"), docs::MarkovChain_T)
        .def(
            "OT", [](const MarkovChain &c, int64_t input) { return matrix(c.OT(input).dense()); },
            py::arg("input"), docs::MarkovChain_OT);


    // Operations ----------------------------------------------------------------------------------

    cls.def("build", &aux_build, py::arg("ends"), py::arg("during"), py::arg("input"),
            py::arg("cell"), docs::MarkovChain_build)
        .def("build_reach", &MarkovChain::build_reach, py::arg("R"), py::arg("input"),
             py::arg("cell"), py::arg("weights") = py::none(), docs::MarkovChain_build_reach)
        .def("build4road", &aux_build4road, py::arg("ends"), py::arg("during"), py::arg("input"),
             py::arg("cell"), docs::MarkovChain_build4road)
        .def("build4road_reach", &MarkovChain::build4road_reach, py::arg("R"), py::arg("input"),
             py::arg("cell"), py::arg("weights") = py::none(), docs::MarkovChain_build4road_reach)
        .def("display", &MarkovChain::display, docs::MarkovChain_display)
        .def("follow", &aux_follow, py::arg("points"), py::arg("radius"), py::arg("inputs"),
             docs::MarkovChain_follow)
        .def("initial_probability", &aux_initial_probability, py::arg("S"),
             docs::MarkovChain_initial_probability)
        .def("joint", &MarkovChain::joint, py::arg("gamma") = 0.2, docs::MarkovChain_joint)
        .def("marginal", &aux_marginal, py::arg("p"), py::arg("dim"), docs::MarkovChain_marginal)
        .def("mean_along", &aux_mean_along, py::arg("p"), py::arg("of"), py::arg("along"),
             docs::MarkovChain_mean_along)
        .def("stretch", &MarkovChain::stretch, py::arg("factor"), docs::MarkovChain_stretch);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &aux_simulate, py::arg("initial_probability"), py::arg("initial_inputs"),
            py::arg("steps"), py::arg("free_inputs") = py::none(),
            py::arg("input_limits") = py::none(), py::arg("gamma") = 0.2,
            docs::MarkovChain_simulate);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
