// bind_hybrid - the Python binding of hybrid
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/dynamics/hybrid_automaton/algorithms/enclose.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/own_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/methods.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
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
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/methods.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "global/python/bindings/bind_methods.h"
#include "global/python/bindings/bindings.h"

#include <array>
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
using cora::tensor::Expr;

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
    // the methods that map the start set, with their default options
    if (name == "hyperplane_map") {
        return alg::HyperplaneMap{};
    }
    if (name == "pancake") {
        return alg::Pancake{};
    }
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
    if (name == "polytope") {
        return alg::PolytopeGuard{methods, boxing, fm_passes};
    }
    if (name == "con_zonotope") {
        return alg::ConZonotopeGuard{methods, guard_order, boxing, fm_passes};
    }
    // an own one; an unknown name is refused with those there are
    dynamics::methods::hybrid_automaton_reach_guard_intersect().require(name);
    return alg::OwnGuard{name};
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
auto aux_transition_from_guard(const py::object &guard, const py::object &r, int64_t target,
                               const std::string &label) {
    // the reset: linear or nonlinear
    const Reset reset = py::isinstance<NonlinearReset>(r) ? Reset(py::cast<NonlinearReset>(r))
                                                          : Reset(py::cast<LinearReset>(r));
    // an interval guard is held as its polytope
    if (py::isinstance<Interval>(guard)) {
        return Transition(py::cast<Interval>(guard), reset, target, label);
    }
    if (py::isinstance<LevelSet>(guard)) {
        return Transition(py::cast<LevelSet>(guard), reset, target, label);
    }
    return Transition(py::cast<Polytope>(guard), reset, target, label);
}

/// A NonlinearReset from Python arguments: f(x, u) runs once on symbolic states and inputs.
auto aux_nonlinear_reset_from_function(const py::function &f, int64_t n, int64_t m, int64_t q) {
    return NonlinearReset(
        [&f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return f(x, u).cast<std::vector<Expr>>();
        },
        n, m, q);
}

/// NonlinearReset `evaluate` for Python.
auto aux_nonlinear_reset_evaluate(const NonlinearReset &r, const py::object &X,
                                  const std::optional<Zonotope> &U, const py::object &u) {
    // a set maps to an enclosing zonotope, points (..., n) to points
    if (py::isinstance<ContSet>(X)) {
        return py::cast(r.evaluate(*set_of(X), U));
    }
    std::optional<Tensor> uu;
    if (!u.is_none()) {
        uu = tensor_of(u, "u");
    }
    return py::object(values(r.evaluate(tensor_of(X, "x"), uu)));
}

/// The output matrices of LinearReset `resolve` from Python arrays.
auto aux_linear_reset_resolve(const LinearReset &r, const std::vector<py::object> &outputs,
                              const std::vector<std::vector<InputBind>> &input_binds) {
    std::vector<Tensor> C;
    C.reserve(outputs.size());
    for (const py::object &o : outputs) {
        C.push_back(matrix_of(o, "outputs"));
    }
    return r.resolve(C, input_binds);
}

/// Location `pot_out` for Python.
auto aux_pot_out(const Location &loc, const py::list &R,
                 const std::vector<std::array<int64_t, 2>> &ranges) {
    std::vector<sets::Set> in;
    in.reserve(R.size());
    for (const py::handle &S : R) {
        in.push_back(set_of(py::reinterpret_borrow<py::object>(S)));
    }
    py::list out;
    for (const sets::Set &S : loc.pot_out(std::move(in), ranges)) {
        out.append(object_of(S));
    }
    return out;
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

using GuardTable =
    std::remove_reference_t<decltype(dynamics::methods::hybrid_automaton_reach_guard_intersect())>;

/// The name of a guard intersection from a name, or from a function that `given` keeps.
std::string aux_guard_name(const py::object &method, std::optional<GuardTable::Given> &given) {
    if (py::isinstance<py::str>(method)) {
        return py::cast<std::string>(method);
    }
    if (!PyCallable_Check(method.ptr())) {
        CORA_FAIL(Error::wrong_value, "guard_intersect is the name of a method or a function "
                                      "f(sets, guard)");
    }
    const GuardTable &table = dynamics::methods::hybrid_automaton_reach_guard_intersect();
    const auto f = py::cast<py::function>(method);
    const std::string name = python_name(f);
    given.emplace(table, name, python_method(table, name, f, python_count(f)));
    return kGiven;
}

/// The result with the name of the function that was given in place of a name.
dynamics::HybridReachSet aux_with_name(dynamics::HybridReachSet R, const py::object &method) {
    if (const std::size_t at = R.trusted.find(kGiven); at != std::string::npos) {
        R.trusted.replace(at, std::string(kGiven).size(),
                          python_name(py::cast<py::function>(method)));
    }
    return R;
}

/// The one algorithm of reach, "standard", with the algorithm of the flows and of the guards.
alg::HybridStandard aux_hybrid_alg(const py::object &time_step, const std::string &algorithm,
                                   const py::object &flow, const std::string &guard_intersect,
                                   const std::vector<std::string> &enclose, int guard_order,
                                   const std::string &box, int fm_passes, bool intersect_invariant,
                                   const py::dict &guard_options) {
    if (algorithm != alg::HybridStandard::name) {
        CORA_FAIL(Error::wrong_value,
                  "alg must be 'standard', the one algorithm of HybridAutomaton.reach, got '" +
                      algorithm + "'");
    }
    alg::HybridStandard a;
    a.time_step = is_number(time_step) ? std::vector<double>{py::cast<double>(time_step)}
                                       : py::cast<std::vector<double>>(time_step);
    a.flow = aux_flows(flow);
    a.intersect_invariant = intersect_invariant;
    a.guard_intersect = hybrid_guard_method(guard_intersect, enclose, guard_order, box, fm_passes);
    // the options of the methods that map the start set; the others have arguments of their own
    py::dict rest;
    for (const auto &item : guard_options) {
        rest[item.first] = item.second;
    }
    if (auto *map = std::get_if<alg::HyperplaneMap>(&a.guard_intersect)) {
        *map = fill_checked(*map, rest);
        refuse_leftovers(rest, field_names<alg::HyperplaneMap>());
    } else if (auto *pancake = std::get_if<alg::Pancake>(&a.guard_intersect)) {
        *pancake = fill_checked(*pancake, rest);
        refuse_leftovers(rest, field_names<alg::Pancake>());
    } else {
        refuse_leftovers(rest, {});
    }
    return a;
}

/// The specifications of reach: a specification, or (specification, locations).
std::vector<HybridSpecification> aux_hybrid_specs(const py::list &specs) {
    std::vector<HybridSpecification> hs;
    for (const py::handle &s : specs) {
        if (py::isinstance<Specification>(s)) {
            hs.push_back({py::cast<Specification>(s), {}});
        } else {
            hs.push_back({py::cast<Specification>(s[py::int_(0)]),
                          py::cast<std::vector<int64_t>>(s[py::int_(1)])});
        }
    }
    return hs;
}

/// The problem of HybridAutomaton `reach` and `verify` from the Python arguments.
HybridReachProblem aux_hybrid_problem(const Zonotope &initial_set, double t_final,
                                      int64_t start_location, double t_start,
                                      const py::object &input_set,
                                      const std::vector<int64_t> &final_locations) {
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
    return p;
}

/// HybridAutomaton `reach` for Python.
auto aux_hybrid_automaton_reach(const HybridAutomaton &HA, const Zonotope &initial_set,
                                double t_final, const py::object &time_step, int64_t start_location,
                                double t_start, const py::object &input_set,
                                const std::vector<int64_t> &final_locations,
                                const std::string &algorithm, const py::object &flow,
                                const py::object &guard_intersect,
                                const std::vector<std::string> &enclose, int guard_order,
                                const std::string &box, int fm_passes, const py::list &specs,
                                bool intersect_invariant, const py::dict &guard_options) {
    const HybridReachProblem p = aux_hybrid_problem(initial_set, t_final, start_location, t_start,
                                                    input_set, final_locations);
    std::optional<GuardTable::Given> given; // an own function, until the call is over
    return aux_with_name(
        HA.reach(p,
                 aux_hybrid_alg(time_step, algorithm, flow, aux_guard_name(guard_intersect, given),
                                enclose, guard_order, box, fm_passes, intersect_invariant,
                                guard_options),
                 aux_hybrid_specs(specs)),
        guard_intersect);
}

/// HybridAutomaton `verify` for Python.
auto aux_hybrid_verify(const HybridAutomaton &HA, const specification::Stl &spec,
                       const Zonotope &initial_set, double t_final, const py::object &time_step,
                       int64_t start_location, double t_start, const py::object &input_set,
                       const std::string &method, const std::string &algorithm,
                       const py::object &flow, const py::object &guard_intersect,
                       const std::vector<std::string> &enclose, int guard_order,
                       const std::string &box, int fm_passes, int64_t refinements,
                       bool intersect_invariant, const py::dict &guard_options) {
    const HybridReachProblem p =
        aux_hybrid_problem(initial_set, t_final, start_location, t_start, input_set, {});
    std::optional<GuardTable::Given> given; // an own function, until the call is over
    return HA.verify(p, spec,
                     aux_hybrid_alg(time_step, algorithm, flow,
                                    aux_guard_name(guard_intersect, given), enclose, guard_order,
                                    box, fm_passes, intersect_invariant, guard_options),
                     method, refinements);
}

/// ParallelHybridAutomaton `verify` for Python.
auto aux_parallel_verify(const ParallelHybridAutomaton &PHA, const specification::Stl &spec,
                         const Zonotope &initial_set, double t_final, const py::object &time_step,
                         const std::vector<int64_t> &start_locations, double t_start,
                         const std::optional<Zonotope> &input_set, const std::string &method,
                         const std::string &algorithm, const py::object &flow,
                         const py::object &guard_intersect, const std::vector<std::string> &enclose,
                         int guard_order, const std::string &box, int fm_passes,
                         int64_t refinements, bool intersect_invariant,
                         const py::dict &guard_options) {
    const ParallelReachProblem p{.initial_set = initial_set,
                                 .start_locations = start_locations,
                                 .t_start = t_start,
                                 .t_final = t_final,
                                 .input_set = input_set};
    std::optional<GuardTable::Given> given; // an own function, until the call is over
    return PHA.verify(p, spec,
                      aux_hybrid_alg(time_step, algorithm, flow,
                                     aux_guard_name(guard_intersect, given), enclose, guard_order,
                                     box, fm_passes, intersect_invariant, guard_options),
                      method, refinements);
}

/// HybridAutomaton `falsify` for Python.
dynamics::FalsifyResult aux_hybrid_falsify(const HybridAutomaton &HA,
                                           const std::vector<specification::Specification> &specs,
                                           const py::object &initial_set, double t_final,
                                           const py::object &input_set, double t_start,
                                           const py::object &input, const std::string &algorithm,
                                           double max_time, std::optional<int64_t> n_const_inp,
                                           std::optional<double> time_step, int64_t start_location,
                                           double big_m, const std::string &dynamics_choice) {
    return dynamics::falsify(
        HA, falsify_problem(initial_set, t_final, input_set, t_start, input), specs,
        {algorithm, max_time, n_const_inp, time_step, big_m, dynamics_choice}, start_location);
}

/// HybridAutomaton `dynamics_encoding_milp` for Python: the sets and inputs one per location.
auto aux_hybrid_dynamics_encoding_milp(const HybridAutomaton &HA, const std::vector<double> &t,
                                       const py::object &initial_set, int64_t start_location,
                                       const py::object &input_set, const py::object &input,
                                       double state_bound, double guard_gap) {
    HybridMilpProblem p{
        .t = t, .initial_set = set_of(initial_set), .start_location = start_location};
    if (!input_set.is_none()) {
        p.input_set = {set_of(input_set)};
    }
    if (!input.is_none()) {
        p.input = {point_of(input, "input")};
    }
    return HA.dynamics_encoding_milp(p, {state_bound, guard_gap});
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

/// ParallelHybridAutomaton `reach` for Python.
auto aux_parallel_reach(const ParallelHybridAutomaton &PHA, const Zonotope &initial_set,
                        double t_final, const py::object &time_step,
                        const std::vector<int64_t> &start_locations, double t_start,
                        const std::optional<Zonotope> &input_set,
                        const std::vector<std::vector<int64_t>> &final_locations,
                        const std::string &algorithm, const py::object &flow,
                        const py::object &guard_intersect, const std::vector<std::string> &enclose,
                        int guard_order, const std::string &box, int fm_passes,
                        const py::list &specs, bool intersect_invariant,
                        const py::dict &guard_options) {
    const ParallelReachProblem p{.initial_set = initial_set,
                                 .start_locations = start_locations,
                                 .t_start = t_start,
                                 .t_final = t_final,
                                 .input_set = input_set,
                                 .final_locations = final_locations};
    std::optional<GuardTable::Given> given; // an own function, until the call is over
    return aux_with_name(
        PHA.reach(p,
                  aux_hybrid_alg(time_step, algorithm, flow, aux_guard_name(guard_intersect, given),
                                 enclose, guard_order, box, fm_passes, intersect_invariant,
                                 guard_options),
                  aux_hybrid_specs(specs)),
        guard_intersect);
}

/// ParallelHybridAutomaton `simulate` for Python.
auto aux_parallel_simulate(const ParallelHybridAutomaton &PHA, const py::object &initial_state,
                           double t_final, const std::vector<int64_t> &start_locations,
                           double t_start, const py::object &input, double time_step) {
    return PHA.simulate({.initial_state = point_of(initial_state, "initial_state"),
                         .start_locations = start_locations,
                         .t_start = t_start,
                         .t_final = t_final,
                         .input = optional_array(input, "input"),
                         .time_step = time_step});
}

/// ParallelHybridAutomaton `simulate_random` for Python.
auto aux_parallel_simulate_random(const ParallelHybridAutomaton &PHA, const Zonotope &initial_set,
                                  double t_final, const std::vector<int64_t> &start_locations,
                                  int64_t num_samples, Rng &rng, double t_start,
                                  const std::optional<Zonotope> &input_set, double time_step) {
    const ParallelReachProblem p{.initial_set = initial_set,
                                 .start_locations = start_locations,
                                 .t_start = t_start,
                                 .t_final = t_final,
                                 .input_set = input_set};
    return PHA.simulate_random(p, num_samples, rng, time_step);
}

/// HybridAutomaton `simulate_random` for Python.
auto aux_hybrid_automaton_simulate_random(const HybridAutomaton &HA, const Zonotope &initial_set,
                                          double t_final, int64_t num_samples, Rng &rng,
                                          int64_t start_location, double t_start,
                                          const std::optional<Zonotope> &input_set,
                                          double time_step) {
    HybridReachProblem p{.initial_set = initial_set,
                         .start_location = start_location,
                         .t_start = t_start,
                         .t_final = t_final};
    if (input_set) {
        p.input_set = {*input_set};
    }
    return HA.simulate_random(p, num_samples, rng, time_step);
}

/// HybridAutomaton `best_initial_location` for Python.
auto aux_hybrid_automaton_best_initial_location(const HybridAutomaton &HA, const py::object &x,
                                                double time_step, const py::object &u) {
    return HA.best_initial_location(point_of(x, "x"), time_step, optional_array(u, "u"));
}

/// HybridAutomaton `identify` for Python.
auto aux_hybrid_automaton_identify(const Trajectory &T, int max_locations, double threshold,
                                   double jump_factor, int window, int replicates, int seed,
                                   const std::string &surfaces, double min_gini, int depth) {
    return HybridAutomaton::identify(T, alg::HybridIdentify{.max_locations = max_locations,
                                                            .threshold = threshold,
                                                            .jump_factor = jump_factor,
                                                            .window = window,
                                                            .replicates = replicates,
                                                            .seed = seed,
                                                            .surfaces = surfaces,
                                                            .min_gini = min_gini,
                                                            .depth = depth});
}


/// NonlinearReset.jacobian: the Jacobians in x and u at a point, as matrices.
py::tuple aux_nonlinear_reset_jacobian(const NonlinearReset &r, const py::object &x,
                                       const py::object &u) {
    const std::optional<Tensor> uu = u.is_none() ? std::nullopt : std::optional(point_of(u, "u"));
    const Jacobians J = r.jacobian(point_of(x, "x"), uu);
    return py::make_tuple(matrix(J.x), matrix(J.u));
}

/// InputBind.__repr__.
std::string aux_input_bind_repr(const InputBind &b) {
    return "InputBind(component=" + std::to_string(b.component) +
           ", index=" + std::to_string(b.index) + ")";
}

/// Transition.reset: the linear or nonlinear reset as itself.
py::object aux_transition_reset(const Transition &t) {
    return std::visit([](const auto &r) { return py::cast(r); }, t.reset());
}

/// ParallelHybridAutomaton.merge_flows: the merged system, a LinearSys or a NonlinearSys.
py::object aux_merge_flows(const ParallelHybridAutomaton &PHA,
                           const std::vector<int64_t> &locations) {
    return std::visit([](const auto &sys) { return py::cast(sys); }, PHA.merge_flows(locations));
}
/// The display and equality of a class that is already bound.
template <class T>
void aux_def_record_and_equality(const char *doc) {
    auto cls = py::reinterpret_borrow<py::class_<T>>(py::type::of<T>());
    def_display(cls);
    def_equality(cls, doc);
}

/// isequal of a reset against the other kind.
template <class T, class Other>
void aux_def_reset_isequal(const char *doc) {
    auto cls = py::reinterpret_borrow<py::class_<T>>(py::type::of<T>());
    cls.def(
        "isequal", [](const T &a, const Other &b, Tol tol) { return a.isequal(b, tol); },
        py::arg("other"), py::arg("tol") = py::none(), doc);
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
        .def_property_readonly(
            "B",
            [](const LinearReset &r) { return r.B() ? py::object(matrix(*r.B())) : py::none(); },
            docs::LinearReset_B)
        .def_property_readonly(
            "c",
            [](const LinearReset &r) { return r.c() ? py::object(values(*r.c())) : py::none(); },
            docs::LinearReset_c)
        .def_property_readonly("pre_state_dim", &LinearReset::pre_state_dim,
                               docs::LinearReset_pre_state_dim)
        .def_property_readonly("post_state_dim", &LinearReset::post_state_dim,
                               docs::LinearReset_post_state_dim)
        .def_property_readonly("input_dim", &LinearReset::input_dim, docs::LinearReset_input_dim)
        .def("evaluate", &aux_linear_reset_evaluate, py::arg("X"), py::arg("U") = py::none(),
             docs::LinearReset_evaluate_ContSet_optionalZonotope)
        .def_static("eye", &LinearReset::eye, py::arg("n"), py::arg("m") = 1, docs::LinearReset_eye)
        .def("lift", &LinearReset::lift, py::arg("N"), py::arg("M"), py::arg("state_bind"),
             py::arg("input_bind"), py::arg("identity"), docs::LinearReset_lift)
        .def_static("synchronize", &LinearReset::synchronize, py::arg("resets"),
                    py::arg("id_states") = std::vector<int64_t>{}, docs::LinearReset_synchronize)
        .def("resolve", &aux_linear_reset_resolve, py::arg("outputs"), py::arg("input_binds"),
             docs::LinearReset_resolve)
        .def("nonlinear_reset", &LinearReset::nonlinear_reset, docs::LinearReset_nonlinear_reset);


    // NonlinearReset ------------------------------------------------------------------------------

    py::class_<NonlinearReset>(m, "NonlinearReset", docs::NonlinearReset)
        .def(py::init(&aux_nonlinear_reset_from_function), py::arg("f"), py::arg("n"), py::arg("m"),
             py::arg("q"),
             docs::NonlinearReset_NonlinearReset_InputVectorField_int64t_int64t_int64t)
        .def_property_readonly("pre_state_dim", &NonlinearReset::pre_state_dim,
                               docs::NonlinearReset_pre_state_dim)
        .def_property_readonly("post_state_dim", &NonlinearReset::post_state_dim,
                               docs::NonlinearReset_post_state_dim)
        .def_property_readonly("input_dim", &NonlinearReset::input_dim,
                               docs::NonlinearReset_input_dim)
        .def_property_readonly("expressions", &NonlinearReset::expressions,
                               docs::NonlinearReset_expressions)
        .def("evaluate", &aux_nonlinear_reset_evaluate, py::arg("X"), py::arg("U") = py::none(),
             py::arg("u") = py::none(), docs::NonlinearReset_evaluate_ContSet_optionalZonotope)
        .def("jacobian", &aux_nonlinear_reset_jacobian, py::arg("x"), py::arg("u") = py::none(),
             docs::NonlinearReset_jacobian)
        .def("lift", &NonlinearReset::lift, py::arg("N"), py::arg("M"), py::arg("state_bind"),
             py::arg("input_bind"), py::arg("identity"), docs::NonlinearReset_lift)
        .def_static("synchronize", &NonlinearReset::synchronize, py::arg("resets"),
                    py::arg("id_states") = std::vector<int64_t>{}, docs::NonlinearReset_synchronize)
        .def("resolve", &NonlinearReset::resolve, py::arg("outputs"), py::arg("input_binds"),
             docs::NonlinearReset_resolve);


    // InputBind -----------------------------------------------------------------------------------

    py::class_<InputBind>(m, "InputBind", docs::InputBind)
        .def(py::init([](int64_t component, int64_t index) { return InputBind{component, index}; }),
             py::arg("component"), py::arg("index"), docs::InputBind)
        .def_readonly("component", &InputBind::component, docs::InputBind_component)
        .def_readonly("index", &InputBind::index, docs::InputBind_index)
        .def("__repr__", &aux_input_bind_repr);


    // Transition ----------------------------------------------------------------------------------

    py::class_<Transition>(m, "Transition", docs::Transition)
        .def(py::init(&aux_transition_from_guard), py::arg("guard"), py::arg("reset"),
             py::arg("target"), py::arg("label") = "",
             docs::Transition_Transition_Region_Reset_int64t_string)
        .def_property_readonly("guard", &Transition::guard, docs::Transition_guard)
        .def_property_readonly("reset", &aux_transition_reset, docs::Transition_reset)
        .def_property_readonly("target", &Transition::target, docs::Transition_target)
        .def_property_readonly("label", &Transition::label, docs::Transition_label)
        .def_property_readonly("is_instant", &Transition::is_instant, docs::Transition_is_instant)
        .def("lift", &Transition::lift, py::arg("N"), py::arg("M"), py::arg("state_bind"),
             py::arg("input_bind"), py::arg("identity"), docs::Transition_lift)
        .def_static("synchronize", &Transition::synchronize, py::arg("transitions"),
                    py::arg("id_states"), py::arg("target"), docs::Transition_synchronize);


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
        .def_property_readonly("dim", &Location::dim, docs::Location_dim)
        .def_property_readonly("output", &Location::output, docs::Location_output)
        .def("with_output", &Location::with_output, py::arg("g"), docs::Location_with_output)
        .def("pot_out", &aux_pot_out, py::arg("R"), py::arg("ranges"), docs::Location_pot_out);


    // HybridReachSet ------------------------------------------------------------------------------

    py::class_<HybridMilp>(m, "HybridMilp", docs::HybridMilp)
        .def_readonly("program", &HybridMilp::program, docs::HybridMilp_program)
        .def_readonly("states", &HybridMilp::states, docs::HybridMilp_states)
        .def_readonly("states_after", &HybridMilp::states_after, docs::HybridMilp_states_after)
        .def_readonly("inputs", &HybridMilp::inputs, docs::HybridMilp_inputs)
        .def_readonly("locations", &HybridMilp::locations, docs::HybridMilp_locations);

    py::class_<HybridReachSet>(m, "HybridReachSet", docs::HybridReachSet)
        .def_readonly("branches", &HybridReachSet::branches, docs::HybridReachSet_branches)
        .def_readonly("verified", &HybridReachSet::verified, docs::HybridReachSet_verified)
        .def_readonly("proven", &HybridReachSet::proven, docs::HybridReachSet_proven)
        .def_readonly("trusted", &HybridReachSet::trusted, docs::HybridReachSet_trusted);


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
             py::arg("intersect_invariant") = false, py::arg("guard_options") = py::dict(),
             docs::HybridAutomaton_reach_HybridReachProblem_HybridReach_vectorHybridSpecification)
        .def("verify", &aux_hybrid_verify, py::arg("spec"), py::arg("initial_set"),
             py::arg("t_final"), py::arg("time_step"), py::arg("start_location") = 0,
             py::arg("t_start") = 0.0, py::arg("input_set") = py::none(),
             py::arg("method") = "signals", py::arg("alg") = "standard",
             py::arg("flow") = py::none(), py::arg("guard_intersect") = "zono_girard",
             py::arg("enclose") = std::vector<std::string>{"box"}, py::arg("guard_order") = 0,
             py::arg("box") = "fm", py::arg("fm_passes") = 10, py::arg("refinements") = 0,
             py::arg("intersect_invariant") = false, py::arg("guard_options") = py::dict(),
             docs::HybridAutomaton_verify)
        .def("falsify", &aux_hybrid_falsify, py::arg("specs"), py::arg("initial_set"),
             py::arg("t_final"), py::arg("input_set") = py::none(), py::arg("t_start") = 0.0,
             py::arg("input") = py::none(), py::arg("algorithm") = "single_opt",
             py::arg("max_time") = 600.0, py::arg("n_const_inp") = py::none(),
             py::arg("time_step") = py::none(), py::arg("start_location") = 0,
             py::arg("big_m") = 1000.0, py::arg("dynamics") = "lin",
             docs::falsify_HybridAutomaton_FalsifyProblem_vectorSpecification_FalsifyOptions_int64t)
        .def("dynamics_encoding_milp", &aux_hybrid_dynamics_encoding_milp, py::arg("t"),
             py::arg("initial_set"), py::arg("start_location") = 0,
             py::arg("input_set") = py::none(), py::arg("input") = py::none(),
             py::arg("state_bound") = HybridMilpOptions{}.state_bound,
             py::arg("guard_gap") = HybridMilpOptions{}.guard_gap,
             docs::HybridAutomaton_dynamics_encoding_milp)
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
                    py::arg("replicates") = 10, py::arg("seed") = 0, py::arg("surfaces") = "exits",
                    py::arg("min_gini") = 0.1, py::arg("depth") = 6,
                    docs::HybridAutomaton_identify_Trajectory_HybridIdentify)
        .def("simulate_random", &aux_hybrid_automaton_simulate_random, py::arg("initial_set"),
             py::arg("t_final"), py::arg("num_samples"), py::arg("rng"),
             py::arg("start_location") = 0, py::arg("t_start") = 0.0,
             py::arg("input_set") = py::none(), py::arg("time_step") = 0.01,
             docs::HybridAutomaton_simulate_random);


    // ParallelHybridAutomaton ---------------------------------------------------------------------

    py::class_<ParallelHybridAutomaton>(m, "ParallelHybridAutomaton", docs::ParallelHybridAutomaton)
        .def(py::init<std::string, std::vector<HybridAutomaton>,
                      std::vector<std::vector<InputBind>>>(),
             py::arg("name"), py::arg("components"), py::arg("input_binds"),
             docs::ParallelHybridAutomaton_ParallelHybridAutomaton)
        .def_property_readonly("name", &ParallelHybridAutomaton::name,
                               docs::ParallelHybridAutomaton_name)
        .def_property_readonly("components", &ParallelHybridAutomaton::components,
                               docs::ParallelHybridAutomaton_components)
        .def_property_readonly("input_binds", &ParallelHybridAutomaton::input_binds,
                               docs::ParallelHybridAutomaton_input_binds)
        .def_property_readonly("state_binds", &ParallelHybridAutomaton::state_binds,
                               docs::ParallelHybridAutomaton_state_binds)
        .def_property_readonly("dim", &ParallelHybridAutomaton::dim,
                               docs::ParallelHybridAutomaton_dim)
        .def_property_readonly("input_dim", &ParallelHybridAutomaton::input_dim,
                               docs::ParallelHybridAutomaton_input_dim)
        .def_property_readonly("number_of_locations", &ParallelHybridAutomaton::number_of_locations,
                               docs::ParallelHybridAutomaton_number_of_locations)
        .def("location_index", &ParallelHybridAutomaton::location_index, py::arg("locations"),
             docs::ParallelHybridAutomaton_location_index)
        .def("location_tuple", &ParallelHybridAutomaton::location_tuple, py::arg("index"),
             docs::ParallelHybridAutomaton_location_tuple)
        .def("location_product", &ParallelHybridAutomaton::location_product, py::arg("locations"),
             docs::ParallelHybridAutomaton_location_product)
        .def("merge_flows", &aux_merge_flows, py::arg("locations"),
             docs::ParallelHybridAutomaton_merge_flows)
        .def("merge_invariants", &ParallelHybridAutomaton::merge_invariants, py::arg("locations"),
             docs::ParallelHybridAutomaton_merge_invariants)
        .def("merge_transition_sets", &ParallelHybridAutomaton::merge_transition_sets,
             py::arg("locations"), docs::ParallelHybridAutomaton_merge_transition_sets)
        .def("reach", &aux_parallel_reach, py::arg("initial_set"), py::arg("t_final"),
             py::arg("time_step"), py::arg("start_locations"), py::arg("t_start") = 0.0,
             py::arg("input_set") = py::none(),
             py::arg("final_locations") = std::vector<std::vector<int64_t>>(),
             py::arg("alg") = "standard", py::arg("flow") = py::none(),
             py::arg("guard_intersect") = "zono_girard",
             py::arg("enclose") = std::vector<std::string>{"box"}, py::arg("guard_order") = 0,
             py::arg("box") = "fm", py::arg("fm_passes") = 10, py::arg("specs") = py::list(),
             py::arg("intersect_invariant") = false, py::arg("guard_options") = py::dict(),
             docs::ParallelHybridAutomaton_reach)
        .def("verify", &aux_parallel_verify, py::arg("spec"), py::arg("initial_set"),
             py::arg("t_final"), py::arg("time_step"), py::arg("start_locations"),
             py::arg("t_start") = 0.0, py::arg("input_set") = py::none(),
             py::arg("method") = "signals", py::arg("alg") = "standard",
             py::arg("flow") = py::none(), py::arg("guard_intersect") = "zono_girard",
             py::arg("enclose") = std::vector<std::string>{"box"}, py::arg("guard_order") = 0,
             py::arg("box") = "fm", py::arg("fm_passes") = 10, py::arg("refinements") = 0,
             py::arg("intersect_invariant") = false, py::arg("guard_options") = py::dict(),
             docs::ParallelHybridAutomaton_verify)
        .def("simulate", &aux_parallel_simulate, py::arg("initial_state"), py::arg("t_final"),
             py::arg("start_locations"), py::arg("t_start") = 0.0, py::arg("input") = py::none(),
             py::arg("time_step") = 0.01, docs::ParallelHybridAutomaton_simulate)
        .def("simulate_random", &aux_parallel_simulate_random, py::arg("initial_set"),
             py::arg("t_final"), py::arg("start_locations"), py::arg("num_samples"), py::arg("rng"),
             py::arg("t_start") = 0.0, py::arg("input_set") = py::none(),
             py::arg("time_step") = 0.01, docs::ParallelHybridAutomaton_simulate_random);


    // Display and equality ------------------------------------------------------------------------

    aux_def_record_and_equality<LinearReset>(docs::LinearReset_isequal_LinearReset_Tol);
    aux_def_record_and_equality<NonlinearReset>(docs::NonlinearReset_isequal_NonlinearReset_Tol);
    aux_def_record_and_equality<Transition>(docs::Transition_isequal);
    aux_def_record_and_equality<Location>(docs::Location_isequal);
    aux_def_record_and_equality<HybridAutomaton>(docs::HybridAutomaton_isequal);
    aux_def_record_and_equality<ParallelHybridAutomaton>(docs::ParallelHybridAutomaton_isequal);
    aux_def_reset_isequal<LinearReset, NonlinearReset>(
        docs::LinearReset_isequal_NonlinearReset_Tol);
    aux_def_reset_isequal<NonlinearReset, LinearReset>(
        docs::NonlinearReset_isequal_LinearReset_Tol);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
