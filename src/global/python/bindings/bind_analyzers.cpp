// bind_analyzers - the Python binding of reachset temporal logic and the analyzers of signals
//
// Rtl, the formulas of reachset temporal logic; ReachSetAnalyzer and TrajectoryAnalyzer, which
// give the signals of atomic propositions on reachable sets and on simulations; and the online
// analyzer with its nodes. The sets are Python objects of any set class.
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/online_analyzer_node.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/reach_set_analyzer.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "cora/specification/trajectory_analyzer.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::specification;
using cora::dynamics::ReachSet;
using cora::dynamics::Trajectory;
using cora::sets::PolyZonotope;
using cora::sets::Set;
using cora::sets::Zonotope;

// NOLINTBEGIN(clones): .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// ReachSetAnalyzer `analyze_time_interval` for Python: the set as a Python object.
void aux_analyze_time_interval(ReachSetAnalyzer &a, const py::object &S, int64_t loc,
                               const StlInterval &I) {
    a.analyze_time_interval(set_of(S), loc, I);
}

/// OnlineAnalyzerNode for Python: the proposition and the window optional.
OnlineAnalyzerNode aux_node(OnlineNodeType type, int64_t idx, std::vector<int64_t> parents,
                            bool drop, std::optional<AtomicProposition> ap,
                            std::optional<StlInterval> interval) {
    return {type, idx, std::move(parents), drop, std::move(ap), std::move(interval)};
}

/// OnlineAnalyzerNode `observe_set` for Python: the set as a Python object.
void aux_node_observe_set(OnlineAnalyzerNode &n, const py::object &S, const StlInterval &I,
                          int64_t loc, bool tentative) {
    n.observe_set(set_of(S), I, loc, tentative);
}

/// OnlineReachSetAnalyzer `observe_set` for Python: the set as a Python object.
void aux_observe_set(OnlineReachSetAnalyzer &a, const py::object &S, const StlInterval &I,
                     int64_t loc, const std::optional<StlInterval> &make_valid) {
    a.observe_set(set_of(S), I, loc, make_valid);
}

/// The analyze and analyze_single rows of ReachSetAnalyzer for reachable sets of class S.
template <class S>
void aux_reach_set_rows(py::class_<ReachSetAnalyzer> &cls) {
    cls.def("analyze", &ReachSetAnalyzer::analyze<S>, py::arg("R"), docs::ReachSetAnalyzer_analyze)
        .def("analyze_single", &ReachSetAnalyzer::analyze_single<S>, py::arg("R"),
             docs::ReachSetAnalyzer_analyze_single);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Reachset temporal logic and the analyzers of signals.
void bind_analyzers(py::module_ &m) {
    // Rtl -----------------------------------------------------------------------------------------

    py::enum_<RtlKind>(m, "RtlKind", "The kinds of a node of a formula of reachset temporal logic")
        .value("all", RtlKind::all)
        .value("and_", RtlKind::and_)
        .value("or_", RtlKind::or_)
        .value("next", RtlKind::next)
        .def_property_readonly(
            "value", [](RtlKind k) { return static_cast<int>(k); }, "The code of the kind.");
    py::class_<Rtl>(m, "Rtl", docs::Rtl)
        .def(py::init<const Stl &>(), py::arg("phi"), docs::Rtl_Rtl)
        .def_property_readonly("kind", &Rtl::kind, docs::Rtl_kind)
        .def_property_readonly("formula", &Rtl::formula, docs::Rtl_formula)
        .def_property_readonly("lhs", &Rtl::lhs, docs::Rtl_lhs)
        .def_property_readonly("rhs", &Rtl::rhs, docs::Rtl_rhs)
        .def_property_readonly("time", &Rtl::time, docs::Rtl_time)
        .def("and_", &Rtl::and_, py::arg("other"), docs::Rtl_and_)
        .def("or_", &Rtl::or_, py::arg("other"), docs::Rtl_or_)
        .def("next", &Rtl::next, py::arg("a"), docs::Rtl_next)
        .def("to_string", &Rtl::to_string, docs::Rtl_to_string)
        .def("__and__", &Rtl::and_)
        .def("__or__", &Rtl::or_)
        .def("__str__", &Rtl::to_string)
        .def("__repr__", [](const Rtl &psi) { return "Rtl(" + psi.to_string() + ")"; });


    // ReachSetAnalyzer ----------------------------------------------------------------------------

    py::class_<ReachSetAnalyzer> rsa(m, "ReachSetAnalyzer", docs::ReachSetAnalyzer);
    rsa.def(py::init<std::map<std::string, AtomicProposition>, double,
                     std::map<std::string, FiniteSignal<bool>>>(),
            py::arg("aps"), py::arg("dur"),
            py::arg("masks") = std::map<std::string, FiniteSignal<bool>>(),
            docs::ReachSetAnalyzer_ReachSetAnalyzer)
        .def_property_readonly("aps", &ReachSetAnalyzer::aps, docs::ReachSetAnalyzer_aps)
        .def_property_readonly("masks", &ReachSetAnalyzer::masks, docs::ReachSetAnalyzer_masks)
        .def("analyze_time_interval", &aux_analyze_time_interval, py::arg("S"), py::arg("loc"),
             py::arg("I"), docs::ReachSetAnalyzer_analyze_time_interval)
        .def("signals", &ReachSetAnalyzer::signals, docs::ReachSetAnalyzer_signals);
    aux_reach_set_rows<Zonotope>(rsa);
    aux_reach_set_rows<PolyZonotope>(rsa);
    aux_reach_set_rows<Set>(rsa);


    // TrajectoryAnalyzer --------------------------------------------------------------------------

    py::class_<TrajectoryAnalyzer>(m, "TrajectoryAnalyzer", docs::TrajectoryAnalyzer)
        .def(py::init<std::map<std::string, AtomicProposition>, Trajectory>(), py::arg("aps"),
             py::arg("traj"), docs::TrajectoryAnalyzer_TrajectoryAnalyzer)
        .def_property_readonly("aps", &TrajectoryAnalyzer::aps, docs::TrajectoryAnalyzer_aps)
        .def_property_readonly("trajectory", &TrajectoryAnalyzer::trajectory,
                               docs::TrajectoryAnalyzer_trajectory)
        .def("analyze", &TrajectoryAnalyzer::analyze, py::arg("m") = 0, py::arg("s") = 0,
             docs::TrajectoryAnalyzer_analyze);


    // OnlineAnalyzerNode --------------------------------------------------------------------------

    py::enum_<OnlineNodeType>(m, "OnlineNodeType", "The operator of a node of the formula graph")
        .value("true_", OnlineNodeType::true_)
        .value("false_", OnlineNodeType::false_)
        .value("ap", OnlineNodeType::ap)
        .value("not_", OnlineNodeType::not_)
        .value("and_", OnlineNodeType::and_)
        .value("or_", OnlineNodeType::or_)
        .value("until", OnlineNodeType::until)
        .def_property_readonly(
            "value", [](OnlineNodeType t) { return static_cast<int>(t); },
            "The code of the operator.");
    py::class_<OnlineAnalyzerNode>(m, "OnlineAnalyzerNode", docs::OnlineAnalyzerNode)
        .def(py::init(&aux_node), py::arg("type"), py::arg("idx"), py::arg("parents"),
             py::arg("drop_propagated") = true, py::arg("ap") = py::none(),
             py::arg("interval") = py::none(), docs::OnlineAnalyzerNode_OnlineAnalyzerNode)
        .def_property_readonly("type", &OnlineAnalyzerNode::type, docs::OnlineAnalyzerNode_type)
        .def_property_readonly("idx", &OnlineAnalyzerNode::idx, docs::OnlineAnalyzerNode_idx)
        .def_property_readonly("parents", &OnlineAnalyzerNode::parents,
                               docs::OnlineAnalyzerNode_parents)
        .def_property_readonly("children", &OnlineAnalyzerNode::children,
                               docs::OnlineAnalyzerNode_children)
        .def_property_readonly("signal", &OnlineAnalyzerNode::signal,
                               docs::OnlineAnalyzerNode_signal)
        .def_property_readonly("prop", &OnlineAnalyzerNode::prop, docs::OnlineAnalyzerNode_prop)
        .def_property_readonly("drop_propagated", &OnlineAnalyzerNode::drop_propagated,
                               docs::OnlineAnalyzerNode_drop_propagated)
        .def_property_readonly("ap", &OnlineAnalyzerNode::ap, docs::OnlineAnalyzerNode_ap)
        .def_property_readonly("interval", &OnlineAnalyzerNode::interval,
                               docs::OnlineAnalyzerNode_interval)
        .def_property_readonly("tentative", &OnlineAnalyzerNode::tentative,
                               docs::OnlineAnalyzerNode_tentative)
        .def("add_child", &OnlineAnalyzerNode::add_child, py::arg("child"),
             docs::OnlineAnalyzerNode_add_child)
        .def("add_parent", &OnlineAnalyzerNode::add_parent, py::arg("parent"),
             docs::OnlineAnalyzerNode_add_parent)
        .def("observe_set", &aux_node_observe_set, py::arg("S"), py::arg("I"), py::arg("loc"),
             py::arg("tentative"), docs::OnlineAnalyzerNode_observe_set)
        .def("propagate", &OnlineAnalyzerNode::propagate, py::arg("children"),
             py::arg("make_valid"), docs::OnlineAnalyzerNode_propagate)
        .def("set_propagated", &OnlineAnalyzerNode::set_propagated, py::arg("parent"), py::arg("I"),
             docs::OnlineAnalyzerNode_set_propagated)
        .def("to_string", &OnlineAnalyzerNode::to_string, docs::OnlineAnalyzerNode_to_string)
        .def("__str__", &OnlineAnalyzerNode::to_string);


    // OnlineReachSetAnalyzer ----------------------------------------------------------------------

    py::class_<OnlineReachSetAnalyzer>(m, "OnlineReachSetAnalyzer", docs::OnlineReachSetAnalyzer)
        .def(py::init<const Stl &, int64_t, bool>(), py::arg("phi"),
             py::arg("propagation_frequency") = 1, py::arg("drop_propagated") = true,
             docs::OnlineReachSetAnalyzer_OnlineReachSetAnalyzer)
        .def_property_readonly("nodes", &OnlineReachSetAnalyzer::nodes,
                               docs::OnlineReachSetAnalyzer_nodes)
        .def_property_readonly("leaves", &OnlineReachSetAnalyzer::leaves,
                               docs::OnlineReachSetAnalyzer_leaves)
        .def_property_readonly("propagation_frequency",
                               &OnlineReachSetAnalyzer::propagation_frequency,
                               docs::OnlineReachSetAnalyzer_propagation_frequency)
        .def_property_readonly("num_observations", &OnlineReachSetAnalyzer::num_observations,
                               docs::OnlineReachSetAnalyzer_num_observations)
        .def("observe_set", &aux_observe_set, py::arg("S"), py::arg("I"), py::arg("loc") = 0,
             py::arg("make_valid") = py::none(), docs::OnlineReachSetAnalyzer_observe_set)
        .def("force_propagation", &OnlineReachSetAnalyzer::force_propagation,
             docs::OnlineReachSetAnalyzer_force_propagation)
        .def("get_verdict", &OnlineReachSetAnalyzer::get_verdict,
             docs::OnlineReachSetAnalyzer_get_verdict);
}

// NOLINTEND(clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
