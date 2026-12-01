// bind_hybrid - the Python binding of hybrid
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An invariant or a guard from Python: a level set or a polytope.
Region region_of(const py::object &o) {
    if (py::isinstance<LevelSet>(o)) return py::cast<LevelSet>(o);
    return py::cast<Polytope>(o);
}

/// The guard intersection method of its Python name, with the enclosure methods.
alg::GuardIntersect hybrid_guard_method(const std::string &name,
                                        const std::vector<std::string> &enclose, int guard_order,
                                        const std::string &box, int fm_passes) {
    // the enclosure methods by their names
    std::vector<alg::Enclose> methods;
    for (const std::string &e : enclose) {
        if (e == "box")
            methods.push_back(alg::Enclose::box);
        else if (e == "pca")
            methods.push_back(alg::Enclose::pca);
        else if (e == "flow")
            methods.push_back(alg::Enclose::flow);
        else
            CORA_FAIL(Error::wrong_value,
                      "reach: enclose is 'box', 'pca' or 'flow', got '" + e + "'");
    }
    // how a cut by a polytope guard is boxed
    alg::CutBox boxing = alg::CutBox::fm;
    if (box == "cert")
        boxing = alg::CutBox::cert;
    else if (box == "both")
        boxing = alg::CutBox::both;
    else if (box != "fm")
        CORA_FAIL(Error::wrong_value, "reach: box is 'fm', 'cert' or 'both', got '" + box + "'");
    // the guard intersection by its name
    if (name == "zono_girard") return alg::ZonoGirard{methods};
    if (name == "nondet_guard") return alg::NondetGuard{methods, boxing, fm_passes};
    if (name == "con_zonotope")
        return alg::ConZonotopeGuard{methods, guard_order, boxing, fm_passes};
    CORA_FAIL(Error::wrong_value, "reach: guard_intersect is 'zono_girard', 'nondet_guard' or "
                                  "'con_zonotope', got '" +
                                      name + "'");
}

/// Sets as a list of their Python classes.
py::list hybrid_sets(const std::vector<Set> &sets) {
    // each set as an object of its own class
    py::list out;
    for (const Set &S : sets) out.append(object_of(S));
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_hybrid(py::module_ &m) {
    // the reset of a transition
    py::class_<LinearReset>(m, "LinearReset", "The reset x+ = A x + B u + c of a transition.")
        .def(py::init([](const Array &A, const py::object &B, const py::object &c) {
                 const auto opt = [](const py::object &o, const char *what,
                                     bool is_matrix) -> std::optional<Tensor> {
                     if (o.is_none()) return std::nullopt;
                     return is_matrix ? matrix_of(o, what) : point_of(o, what);
                 };
                 return LinearReset(tensor_of(A, "A"), opt(B, "B", true), opt(c, "c", false));
             }),
             py::arg("A"), py::arg("B") = py::none(), py::arg("c") = py::none(),
             "x+ = A x + B u + c: A (n+, n), B (n+, m) and c (n+) optional")
        .def_property_readonly(
            "A", [](const LinearReset &r) { return matrix(r.A()); }, "The state map A")
        .def(
            "evaluate",
            [](const LinearReset &r, const py::object &X, const std::optional<Zonotope> &U) {
                // a set maps to a set, points (..., n) to points
                if (py::isinstance<ContSet>(X)) return object_of(r.evaluate(*set_of(X), U));
                return py::object(values(r.evaluate(point_of(X, "x"))));
            },
            py::arg("X"), py::arg("U") = py::none(),
            "The image A X + B U + c of a zonotope or a bundle, or of points (..., n)");
    py::class_<Transition>(m, "Transition", "A jump: guard, reset and target location.")
        .def(py::init([](const py::object &guard, const LinearReset &reset, int64_t target) {
                 // a box guard is held as its polytope
                 if (py::isinstance<Interval>(guard))
                     return Transition(py::cast<Interval>(guard), reset, target);
                 if (py::isinstance<LevelSet>(guard))
                     return Transition(py::cast<LevelSet>(guard), reset, target);
                 return Transition(py::cast<Polytope>(guard), reset, target);
             }),
             py::arg("guard"), py::arg("reset"), py::arg("target"),
             "The jump to location `target` (0-based) through the guard (a Polytope, an Interval "
             "or a "
             "LevelSet)")
        .def_property_readonly("guard", &Transition::guard, "The guard: a polytope or a level set")
        .def_property_readonly("reset", &Transition::reset, "The reset")
        .def_property_readonly("target", &Transition::target, "The target location, 0-based");
    // the location, with its flow and invariant (a polytope or a level set)
    py::class_<Location>(m, "Location", "A location: invariant, transitions and flow.")
        .def(py::init([](const std::string &name, const py::object &inv,
                         const std::vector<Transition> &trans, const LinearSys &flow,
                         const py::object &c) {
                 return Location(name, region_of(inv), trans, flow,
                                 c.is_none() ? std::nullopt
                                             : std::optional<Tensor>(point_of(c, "c")));
             }),
             py::arg("name"), py::arg("invariant"), py::arg("transitions"), py::arg("flow"),
             py::arg("c") = py::none(), "x' = A x + B u + c of the flow inside the invariant")
        // a parametric flow and a nonlinear flow take the invariant too
        .def(py::init([](const std::string &name, const py::object &inv,
                         const std::vector<Transition> &trans, const LinParamSys &flow) {
                 return Location(name, region_of(inv), trans, flow);
             }),
             py::arg("name"), py::arg("invariant"), py::arg("transitions"), py::arg("flow"),
             "x' = A x + B u + c of a LinParamSys flow (its own c) inside the invariant")
        .def(py::init([](const std::string &name, const py::object &inv,
                         const std::vector<Transition> &trans, const NonlinearSys &flow) {
                 return Location(name, region_of(inv), trans, flow);
             }),
             py::arg("name"), py::arg("invariant"), py::arg("transitions"), py::arg("flow"),
             "x' = f(x, u) of a NonlinearSys flow inside the invariant")
        // the parts of the location
        .def_property_readonly("name", &Location::name, "The name")
        .def_property_readonly("invariant", &Location::invariant,
                               "The invariant: a polytope or a level set")
        .def_property_readonly("transitions", &Location::transitions, "The transitions")
        .def_property_readonly(
            "flow",
            [](const Location &L) {
                return std::visit([](const auto &f) { return py::cast(f); }, L.flow());
            },
            "The flow: a LinearSys, LinParamSys or NonlinearSys")
        .def_property_readonly(
            "c", [](const Location &L) { return values(L.c()); }, "The offset c of a linear flow")
        .def_property_readonly("dim", &Location::dim, "The number of states");
    // the results: one branch per visit of a location
    py::class_<LocationReachSet>(m, "LocationReachSet", "The sets of one visit of a location.")
        .def_readonly("location", &LocationReachSet::location, "The location, 0-based")
        .def_readonly("parent", &LocationReachSet::parent, "The branch that jumped here, -1 none")
        .def_property_readonly(
            "time_point", [](const LocationReachSet &R) { return hybrid_sets(R.time_point); },
            "The sets at the step times")
        .def_property_readonly(
            "time_interval", [](const LocationReachSet &R) { return hybrid_sets(R.time_interval); },
            "The sets over the steps")
        .def_readonly("time_point_times", &LocationReachSet::time_point_times,
                      "The times [lower, upper] of the time-point sets")
        .def_readonly("time_interval_times", &LocationReachSet::time_interval_times,
                      "The times [lower, upper] of the time-interval sets");
    py::class_<HybridReachSet>(m, "HybridReachSet", "The branches of reach and its verdict.")
        .def_readonly("branches", &HybridReachSet::branches, "One per visit of a location")
        .def_readonly("verified", &HybridReachSet::verified, "Whether every specification held");
    // the automaton, and reach with the problem and the algorithm as keywords
    py::class_<HybridAutomaton>(m, "HybridAutomaton", "A hybrid automaton of linear locations.")
        .def(py::init<std::string, std::vector<Location>>(), py::arg("name"), py::arg("locations"),
             "The automaton; the locations are numbered from 0")
        .def_property_readonly("name", &HybridAutomaton::name, "The name")
        .def_property_readonly("locations", &HybridAutomaton::locations, "The locations")
        .def(
            "reach",
            [](const HybridAutomaton &HA, const Zonotope &initial_set, double t_final,
               const py::object &time_step, int64_t start_location, double t_start,
               const py::object &input_set, const std::vector<int64_t> &final_locations,
               int taylor_terms, int zonotope_order, int intermediate_terms,
               const std::string &guard_intersect, const std::vector<std::string> &enclose,
               int guard_order, const std::string &box, int fm_passes, const py::list &specs) {
                HybridReachProblem p;
                p.initial_set = initial_set;
                p.t_final = t_final;
                p.start_location = start_location;
                p.t_start = t_start;
                p.final_locations = final_locations;
                // one input set, or a list of one per location
                if (py::isinstance<Zonotope>(input_set))
                    p.input_set = {py::cast<Zonotope>(input_set)};
                else if (!input_set.is_none())
                    p.input_set = py::cast<std::vector<Zonotope>>(input_set);
                alg::HybridStandard a;
                a.time_step = is_number(time_step)
                                  ? std::vector<double>{py::cast<double>(time_step)}
                                  : py::cast<std::vector<double>>(time_step);
                a.taylor_terms = taylor_terms;
                a.zonotope_order = zonotope_order;
                a.intermediate_terms = intermediate_terms;
                a.guard_intersect =
                    hybrid_guard_method(guard_intersect, enclose, guard_order, box, fm_passes);
                // a specification, or (specification, locations)
                std::vector<HybridSpecification> hs;
                for (const py::handle &s : specs) {
                    if (py::isinstance<Specification>(s))
                        hs.push_back({py::cast<Specification>(s), {}});
                    else
                        hs.push_back({py::cast<Specification>(s[py::int_(0)]),
                                      py::cast<std::vector<int64_t>>(s[py::int_(1)])});
                }
                return HA.reach(p, a, hs);
            },
            // the keywords, with the defaults of HybridReachProblem and alg::HybridStandard
            py::arg("initial_set"), py::arg("t_final"), py::arg("time_step"),
            // where and when the analysis starts, and what it takes as input
            py::arg("start_location") = 0, py::arg("t_start") = 0.0,
            py::arg("input_set") = py::none(), py::arg("final_locations") = std::vector<int64_t>(),
            py::arg("taylor_terms") = 10, py::arg("zonotope_order") = 50,
            py::arg("intermediate_terms") = 2, py::arg("guard_intersect") = "zono_girard",
            py::arg("enclose") = std::vector<std::string>{"box"}, py::arg("guard_order") = 0,
            py::arg("box") = "fm", py::arg("fm_passes") = 10, py::arg("specs") = py::list(),
            "The reachable sets up to t_final (alg::HybridStandard); specs are Specifications or "
            "(Specification, [locations]) pairs")
        // runs, the start location of a run, and identification
        .def(
            "simulate",
            [](const HybridAutomaton &HA, const py::object &initial_state, double t_final,
               const py::object &start_location, double t_start, const py::object &input,
               double time_step) {
                HybridSimulationProblem p{.initial_state = point_of(initial_state, "initial_state"),
                                          .t_start = t_start,
                                          .t_final = t_final,
                                          .input = optional_array(input, "input"),
                                          .time_step = time_step};
                // one location for every run, or one per run
                if (is_number(start_location))
                    p.start_location = py::cast<int64_t>(start_location);
                else
                    p.start_locations = py::cast<std::vector<int64_t>>(start_location);
                const HybridSimulation r = HA.simulate(p);
                return py::make_tuple(r.runs, values(r.locations));
            },
            py::arg("initial_state"), py::arg("t_final"), py::arg("start_location") = 0,
            py::arg("t_start") = 0.0, py::arg("input") = py::none(), py::arg("time_step") = 0.01,
            "Runs from initial_state (n) or (M, n): (Trajectory, locations (M, K + 1), -1 after "
            "a run stops)")
        // the location a run starts in, and identification
        .def(
            "best_initial_location",
            [](const HybridAutomaton &HA, const py::object &x, double time_step,
               const py::object &u) {
                return HA.best_initial_location(point_of(x, "x"), time_step,
                                                optional_array(u, "u"));
            },
            py::arg("x"), py::arg("time_step"), py::arg("u") = py::none(),
            "The location to simulate the run x (K, n) from (CORA's bestInitialMode)")
        // identification with the options of alg::HybridIdentify
        .def_static(
            "identify",
            [](const Trajectory &T, int max_locations, double threshold, double jump_factor,
               int window, int replicates, int seed) {
                return HybridAutomaton::identify(T,
                                                 alg::HybridIdentify{.max_locations = max_locations,
                                                                     .threshold = threshold,
                                                                     .jump_factor = jump_factor,
                                                                     .window = window,
                                                                     .replicates = replicates,
                                                                     .seed = seed});
            },
            py::arg("trajectories"), py::arg("max_locations") = 10, py::arg("threshold") = 0.1,
            py::arg("jump_factor") = 10.0, py::arg("window") = 0, py::arg("replicates") = 10,
            py::arg("seed") = 0,
            "The automaton fit to the state trajectories: clusters of local affine models, "
            "exit surfaces from the observed switches and jumps");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
