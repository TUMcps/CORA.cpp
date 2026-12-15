// bind_hybrid - the Python binding of hybrid
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An invariant or a guard from Python: a level set or a polytope.
Region region_of(const py::object &o) {
    if (py::isinstance<LevelSet>(o)) {
        return py::cast<LevelSet>(o);
    }
    return py::cast<Polytope>(o);
}

/// The guard intersection method of its Python name, with the enclosure methods.
alg::GuardIntersect hybrid_guard_method(const std::string &name,
                                        const std::vector<std::string> &enclose, int guard_order,
                                        const std::string &box, int fm_passes) {
    // the enclosure methods by their names
    std::vector<alg::Enclose> methods;
    for (const std::string &e : enclose) {
        if (e == "box") {
            methods.push_back(alg::Enclose::box);
        } else if (e == "pca") {
            methods.push_back(alg::Enclose::pca);
        } else if (e == "flow") {
            methods.push_back(alg::Enclose::flow);
        } else {
            CORA_FAIL(Error::wrong_value, "enclose is 'box', 'pca' or 'flow', got '" + e + "'");
        }
    }
    // how a cut by a polytope guard is boxed
    alg::CutBox boxing = alg::CutBox::fm;
    if (box == "cert") {
        boxing = alg::CutBox::cert;
    } else if (box == "both") {
        boxing = alg::CutBox::both;
    } else if (box != "fm") {
        CORA_FAIL(Error::wrong_value, "box is 'fm', 'cert' or 'both', got '" + box + "'");
    }
    // the guard intersection by its name
    if (name == "zono_girard") {
        return alg::ZonoGirard{methods};
    }
    if (name == "nondet_guard") {
        return alg::NondetGuard{methods, boxing, fm_passes};
    }
    if (name == "con_zonotope") {
        return alg::ConZonotopeGuard{methods, guard_order, boxing, fm_passes};
    }
    CORA_FAIL(Error::wrong_value, "guard_intersect is 'zono_girard', 'nondet_guard' or "
                                  "'con_zonotope', got '" +
                                      name + "'");
}

/// A LinearReset from Python arguments.
auto aux_linear_reset_from_matrices(const Array &A, const py::object &B, const py::object &c) {
    const auto opt = [](const py::object &o, const char *what,
                        bool is_matrix) -> std::optional<Tensor> {
        if (o.is_none()) {
            return std::nullopt;
        }
        return is_matrix ? matrix_of(o, what) : point_of(o, what);
    };
    return LinearReset(tensor_of(A, "A"), opt(B, "B", true), opt(c, "c", false));
}

/// LinearReset `evaluate` for Python.
auto aux_linear_reset_evaluate(const LinearReset &r, const py::object &X,
                               const std::optional<Zonotope> &U) {
    // a set maps to a set, points (..., n) to points
    if (py::isinstance<ContSet>(X)) {
        return object_of(r.evaluate(*set_of(X), U));
    }
    return py::object(values(r.evaluate(point_of(X, "x"))));
}

/// A Transition from Python arguments.
auto aux_transition_from_guard(const py::object &guard, const LinearReset &reset, int64_t target) {
    // an interval guard is held as its polytope
    if (py::isinstance<Interval>(guard)) {
        return Transition(py::cast<Interval>(guard), reset, target);
    }
    if (py::isinstance<LevelSet>(guard)) {
        return Transition(py::cast<LevelSet>(guard), reset, target);
    }
    return Transition(py::cast<Polytope>(guard), reset, target);
}

/// A Location from Python arguments.
auto aux_location_from_linear_sys(const std::string &name, const py::object &inv,
                                  const std::vector<Transition> &trans, const LinearSys &flow,
                                  const py::object &c) {
    return Location(name, region_of(inv), trans, flow,
                    c.is_none() ? std::nullopt : std::optional<Tensor>(point_of(c, "c")));
}

/// A Location from Python arguments.
auto aux_location_from_lin_param_sys(const std::string &name, const py::object &inv,
                                     const std::vector<Transition> &trans,
                                     const LinParamSys &flow) {
    return Location(name, region_of(inv), trans, flow);
}

/// A Location from Python arguments.
auto aux_location_from_nonlinear_sys(const std::string &name, const py::object &inv,
                                     const std::vector<Transition> &trans,
                                     const NonlinearSys &flow) {
    return Location(name, region_of(inv), trans, flow);
}

/// Location `flow` for Python.
auto aux_location_flow(const Location &L) {
    return std::visit([](const auto &f) { return py::cast(f); }, L.flow());
}

/// The flow of an algorithm written in Python that goes step by step (a generator function): it
/// runs in the locations of the class whose reach it is registered for.
class PythonFlow final : public alg::FlowAlgorithm::Concept {
  public:
    /// The flow of the configured algorithm `configured` (my_steps(time_step=0.1)).
    explicit PythonFlow(py::object configured) : configured_(std::move(configured)) {}

    /// The name it is registered under.
    std::string name() const override { return py::cast<std::string>(configured_.attr("name")); }

    /// Nothing: its options were checked when it was configured.
    void validate(double) const override {}

    /// Its option time_step, 0 without one.
    double time_step() const override {
        const py::dict options = configured_.attr("options");
        return options.contains("time_step") ? py::cast<double>(options["time_step"]) : 0.0;
    }

    /// No C++ struct.
    const void *target(const std::type_info &) const override { return nullptr; }

    /// Whether it is an algorithm of LinearSys.reach.
    bool fits(const LinearSys &) const override { return owner() == "LinearSys.reach"; }

    /// Whether it is an algorithm of LinParamSys.reach.
    bool fits(const LinParamSys &) const override { return owner() == "LinParamSys.reach"; }

    /// Whether it is an algorithm of NonlinearSys.reach.
    bool fits(const NonlinearSys &) const override { return owner() == "NonlinearSys.reach"; }

    /// The steps that its function yields on `sys`.
    alg::Steps<> start(const LinearSys &sys, const ReachProblem<> &problem,
                       double time_step) const override {
        return steps(py::cast(sys), problem, time_step);
    }

    /// The steps that its function yields on `sys`.
    alg::Steps<> start(const LinParamSys &sys, const ReachProblem<> &problem,
                       double time_step) const override {
        return steps(py::cast(sys), problem, time_step);
    }

    /// The steps that its function yields on `sys`.
    alg::Steps<> start(const NonlinearSys &sys, const ReachProblem<> &problem,
                       double time_step) const override {
        return steps(py::cast(sys), problem, time_step);
    }

  private:
    /// The operation it is registered for, "LinearSys.reach".
    std::string owner() const { return py::cast<std::string>(configured_.attr("_cora_owner")); }

    /// The generator of its function on the system with its options, time_step that of the
    /// location, after the checks of its own.
    alg::Steps<> steps(const py::object &sys, const ReachProblem<> &problem,
                       double time_step) const {
        py::dict options = py::dict(configured_.attr("options"));
        if (options.contains("time_step")) {
            options["time_step"] = time_step;
        }
        const py::object algorithm = configured_.attr("algorithm");
        const py::object call = py::cast(problem);
        algorithm.attr("check_call")(sys, call, options);
        return GeneratorSteps(algorithm.attr("function")(sys, call, **options),
                              *problem.initial_set);
    }

    /// The algorithm with its options, as my_steps(time_step=0.1) returns it.
    py::object configured_;
};

/// The algorithms of C++ that a location runs as its flow.
using FlowStructs =
    std::variant<alg::Standard, alg::WrappingFree, alg::FromStart, alg::Decomposition,
                 alg::LinParamStandard, alg::Linearization, alg::LinearizationAdaptive>;

/// The algorithm of a flow from Python: an object of cora.dynamics.alg, or one's own that goes step
/// by step; one with run only, or anything else, is refused with what is needed.
alg::FlowAlgorithm aux_flow_algorithm(const py::handle &flow) {
    if (const std::optional<FlowStructs> chosen = variant_of_object<FlowStructs>(flow)) {
        return std::visit([](const auto &a) { return alg::FlowAlgorithm(a); }, *chosen);
    }
    const std::string shown = py::str(py::repr(flow));
    if (!py::hasattr(flow, "_cora_owner")) {
        CORA_FAIL(Error::wrong_value,
                  "flow takes algorithms that go step by step (cora.dynamics.alg.Standard, "
                  "alg.Linearization, ... or one's own whose function yields its steps), got " +
                      shown);
    }
    if (!py::cast<bool>(flow.attr("_cora_steps"))) {
        CORA_FAIL(Error::wrong_value,
                  "the flow " + shown +
                      " has run only; a flow goes step by step: its function must yield "
                      "cora.dynamics.Step(time_point=..., time_interval=...) for each step instead "
                      "of returning the sets");
    }
    return alg::FlowAlgorithm(
        std::make_shared<const PythonFlow>(py::reinterpret_borrow<py::object>(flow)));
}

/// The flows from Python: none, one algorithm for every location, or a list of one per location.
std::vector<alg::FlowAlgorithm> aux_flows(const py::object &flow) {
    std::vector<alg::FlowAlgorithm> flows;
    if (flow.is_none()) {
        return flows;
    }
    if (!py::isinstance<py::list>(flow) && !py::isinstance<py::tuple>(flow)) {
        flows.push_back(aux_flow_algorithm(flow));
        return flows;
    }
    for (const py::handle &f : flow) {
        flows.push_back(aux_flow_algorithm(f));
    }
    return flows;
}

/// HybridAutomaton `reach` for Python.
auto aux_hybrid_automaton_reach(const HybridAutomaton &HA, const Zonotope &initial_set,
                                double t_final, const py::object &time_step, int64_t start_location,
                                double t_start, const py::object &input_set,
                                const std::vector<int64_t> &final_locations,
                                const std::string &algorithm, const py::object &flow,
                                const std::string &guard_intersect,
                                const std::vector<std::string> &enclose, int guard_order,
                                const std::string &box, int fm_passes, const py::list &specs) {
    HybridReachProblem p;
    p.initial_set = initial_set;
    p.t_final = t_final;
    p.start_location = start_location;
    p.t_start = t_start;
    p.final_locations = final_locations;
    // one input set, or a list of one per location
    if (py::isinstance<Zonotope>(input_set)) {
        p.input_set = {py::cast<Zonotope>(input_set)};
    } else if (!input_set.is_none()) {
        p.input_set = py::cast<std::vector<Zonotope>>(input_set);
    }
    // the one algorithm, "standard", with the algorithm of the flows
    if (algorithm != alg::HybridStandard::name) {
        CORA_FAIL(Error::wrong_value,
                  "alg must be 'standard', the one algorithm of HybridAutomaton.reach, got '" +
                      algorithm + "'");
    }
    alg::HybridStandard a;
    a.time_step = is_number(time_step) ? std::vector<double>{py::cast<double>(time_step)}
                                       : py::cast<std::vector<double>>(time_step);
    a.flow = aux_flows(flow);
    a.guard_intersect = hybrid_guard_method(guard_intersect, enclose, guard_order, box, fm_passes);
    // a specification, or (specification, locations)
    std::vector<HybridSpecification> hs;
    for (const py::handle &s : specs) {
        if (py::isinstance<Specification>(s)) {
            hs.push_back({py::cast<Specification>(s), {}});
        } else {
            hs.push_back({py::cast<Specification>(s[py::int_(0)]),
                          py::cast<std::vector<int64_t>>(s[py::int_(1)])});
        }
    }
    return HA.reach(p, a, hs);
}

/// HybridAutomaton `simulate` for Python.
auto aux_hybrid_automaton_simulate(const HybridAutomaton &HA, const py::object &initial_state,
                                   double t_final, const py::object &start_location, double t_start,
                                   const py::object &input, double time_step) {
    HybridSimulationProblem p{.initial_state = point_of(initial_state, "initial_state"),
                              .t_start = t_start,
                              .t_final = t_final,
                              .input = optional_array(input, "input"),
                              .time_step = time_step};
    // one location for every run, or one per run
    if (is_number(start_location)) {
        p.start_location = py::cast<int64_t>(start_location);
    } else {
        p.start_locations = py::cast<std::vector<int64_t>>(start_location);
    }
    return HA.simulate(p);
}

/// HybridAutomaton `best_initial_location` for Python.
auto aux_hybrid_automaton_best_initial_location(const HybridAutomaton &HA, const py::object &x,
                                                double time_step, const py::object &u) {
    return HA.best_initial_location(point_of(x, "x"), time_step, optional_array(u, "u"));
}

/// HybridAutomaton `identify` for Python.
auto aux_hybrid_automaton_identify(const Trajectory &T, int max_locations, double threshold,
                                   double jump_factor, int window, int replicates, int seed) {
    return HybridAutomaton::identify(T, alg::HybridIdentify{.max_locations = max_locations,
                                                            .threshold = threshold,
                                                            .jump_factor = jump_factor,
                                                            .window = window,
                                                            .replicates = replicates,
                                                            .seed = seed});
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_hybrid(py::module_ &m) {
    // LinearReset ---------------------------------------------------------------------------------

    py::class_<LinearReset>(m, "LinearReset", docs::LinearReset)
        .def(py::init(&aux_linear_reset_from_matrices), py::arg("A"), py::arg("B") = py::none(),
             py::arg("c") = py::none(), docs::LinearReset_LinearReset)
        .def_property_readonly(
            "A", [](const LinearReset &r) { return matrix(r.A()); }, docs::LinearReset_A)
        .def("evaluate", &aux_linear_reset_evaluate, py::arg("X"), py::arg("U") = py::none(),
             docs::LinearReset_evaluate_ContSet_optionalZonotope);


    // Transition ----------------------------------------------------------------------------------

    py::class_<Transition>(m, "Transition", docs::Transition)
        .def(py::init(&aux_transition_from_guard), py::arg("guard"), py::arg("reset"),
             py::arg("target"), docs::Transition_Transition_Region_LinearReset_int64t)
        .def_property_readonly("guard", &Transition::guard, docs::Transition_guard)
        .def_property_readonly("reset", &Transition::reset, docs::Transition_reset)
        .def_property_readonly("target", &Transition::target, docs::Transition_target);


    // Location ------------------------------------------------------------------------------------

    py::class_<Location>(m, "Location", docs::Location)
        .def(py::init(&aux_location_from_linear_sys), py::arg("name"), py::arg("invariant"),
             py::arg("transitions"), py::arg("flow"), py::arg("c") = py::none(),
             docs::Location_Location_string_Region_vectorTransition_LinearSys_optionalTensor)
        .def(py::init(&aux_location_from_lin_param_sys), py::arg("name"), py::arg("invariant"),
             py::arg("transitions"), py::arg("flow"),
             docs::Location_Location_string_Region_vectorTransition_LinParamSys)
        .def(py::init(&aux_location_from_nonlinear_sys), py::arg("name"), py::arg("invariant"),
             py::arg("transitions"), py::arg("flow"),
             docs::Location_Location_string_Region_vectorTransition_NonlinearSys)
        .def_property_readonly("name", &Location::name, docs::Location_name)
        .def_property_readonly("invariant", &Location::invariant, docs::Location_invariant)
        .def_property_readonly("transitions", &Location::transitions, docs::Location_transitions)
        .def_property_readonly("flow", &aux_location_flow, docs::Location_flow)
        .def_property_readonly(
            "c", [](const Location &L) { return values(L.c()); }, docs::Location_c)
        .def_property_readonly("dim", &Location::dim, docs::Location_dim);


    // HybridReachSet ------------------------------------------------------------------------------

    py::class_<HybridReachSet>(m, "HybridReachSet", docs::HybridReachSet)
        .def_readonly("branches", &HybridReachSet::branches, docs::HybridReachSet_branches)
        .def_readonly("verified", &HybridReachSet::verified, docs::HybridReachSet_verified);


    // HybridAutomaton -----------------------------------------------------------------------------

    py::class_<HybridAutomaton>(m, "HybridAutomaton", docs::HybridAutomaton)
        .def(py::init<std::string, std::vector<Location>>(), py::arg("name"), py::arg("locations"),
             docs::HybridAutomaton_HybridAutomaton)
        .def_property_readonly("name", &HybridAutomaton::name, docs::HybridAutomaton_name)
        .def_property_readonly("locations", &HybridAutomaton::locations,
                               docs::HybridAutomaton_locations)
        .def("reach", &aux_hybrid_automaton_reach, py::arg("initial_set"), py::arg("t_final"),
             py::arg("time_step"), py::arg("start_location") = 0, py::arg("t_start") = 0.0,
             py::arg("input_set") = py::none(), py::arg("final_locations") = std::vector<int64_t>(),
             py::arg("alg") = "standard", py::arg("flow") = py::none(),
             py::arg("guard_intersect") = "zono_girard",
             py::arg("enclose") = std::vector<std::string>{"box"}, py::arg("guard_order") = 0,
             py::arg("box") = "fm", py::arg("fm_passes") = 10, py::arg("specs") = py::list(),
             docs::HybridAutomaton_reach_HybridReachProblem_HybridReach_vectorHybridSpecification)
        .def("simulate", &aux_hybrid_automaton_simulate, py::arg("initial_state"),
             py::arg("t_final"), py::arg("start_location") = 0, py::arg("t_start") = 0.0,
             py::arg("input") = py::none(), py::arg("time_step") = 0.01,
             docs::HybridAutomaton_simulate)
        .def("best_initial_location", &aux_hybrid_automaton_best_initial_location, py::arg("x"),
             py::arg("time_step"), py::arg("u") = py::none(),
             docs::HybridAutomaton_best_initial_location)
        .def_static("identify", &aux_hybrid_automaton_identify, py::arg("trajectories"),
                    py::arg("max_locations") = 10, py::arg("threshold") = 0.1,
                    py::arg("jump_factor") = 10.0, py::arg("window") = 0,
                    py::arg("replicates") = 10, py::arg("seed") = 0,
                    docs::HybridAutomaton_identify_Trajectory_HybridIdentify);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
