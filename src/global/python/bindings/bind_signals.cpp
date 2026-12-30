// bind_signals - the Python binding of the truth values and the logic signals
//
// Kleene and FourValued are enums with the methods and_, or_ and not_ and the operators &, | and
// ~; PointSegmentSignal, KleeneSignal and FourValuedSignal are the three instances of the signal
// template, FiniteSignal and FiniteKleeneSignal the two of the finite one.
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/tentative_kleene_signal.h"
#include "cora/specification/truth_value.h"
#include "global/python/bindings/bindings.h"

#include <pybind11/functional.h>

#include <concepts>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::specification;

// NOLINTBEGIN(clones): .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The last time of a value as a Python tuple (time, closed).
template <TruthValue V>
py::tuple aux_find_last(const PointSegmentSignal<V> &s, V match) {
    const StlEndpoint e = s.find_last(match);
    return py::make_tuple(e.value, e.closed);
}

/// The docstrings of the members of a truth-value enum: and_, or_, not_, from_bool.
struct TruthValueDocs {
    const char *and_, *or_, *not_, *from_bool;
};

/// The members of the truth-value enum V.
template <class V, class FromBool>
void aux_truth_value(py::enum_<V> &cls, FromBool from_bool, const TruthValueDocs &doc) {
    cls.def(
           "and_", [](V a, V b) { return and_(a, b); }, py::arg("other"), doc.and_)
        .def(
            "or_", [](V a, V b) { return or_(a, b); }, py::arg("other"), doc.or_)
        .def(
            "not_", [](V a) { return not_(a); }, doc.not_)
        .def(
            "__and__", [](V a, V b) { return a & b; }, py::is_operator(), doc.and_)
        .def(
            "__or__", [](V a, V b) { return a | b; }, py::is_operator(), doc.or_)
        .def(
            "__invert__", [](V a) { return ~a; }, doc.not_)
        .def_static("from_bool", from_bool, py::arg("b"), doc.from_bool)
        .def_property_readonly(
            "value", [](V a) { return static_cast<int>(a); }, "The code of the truth value.")
        .def(
            "__bool__",
            [](V a) {
                if (a != true_value<V>() && a != false_value<V>()) {
                    CORA_FAIL(Error::wrong_value,
                              "the truth value is open, neither true nor false: compare "
                                  "it, as in v == type(v).true_");
                }
                return a == true_value<V>();
            },
            "True or False; an error for a value that is open.");
}

/// The members of a point-segment signal of the values V, with the ones of its type.
template <TruthValue V>
void aux_signal(py::class_<PointSegmentSignal<V>> &cls) {
    using S = PointSegmentSignal<V>;
    const StlInterval all(0, std::numeric_limits<double>::infinity());
    cls.def(py::init<std::vector<double>, std::vector<V>>(), py::arg("time_points"),
            py::arg("values"))
        .def_static("indicator", &S::indicator, py::arg("I"), py::arg("val"),
                    py::arg("default_value"), docs::PointSegmentSignal_indicator)
        .def_static("uniform_signal", &S::uniform_signal, py::arg("val"),
                    docs::PointSegmentSignal_uniform_signal)
        .def_property_readonly("time_points", &S::time_points, docs::PointSegmentSignal_time_points)
        .def_property_readonly("values", &S::values, docs::PointSegmentSignal_values)
        .def("all_true", &S::all_true, py::arg("I") = all, py::arg("match") = true_value<V>(),
             docs::PointSegmentSignal_all_true)
        .def("any_true", &S::any_true, py::arg("I") = all, py::arg("match") = true_value<V>(),
             docs::PointSegmentSignal_any_true)
        .def_static("and_", &S::and_, py::arg("signals"), docs::PointSegmentSignal_and_)
        .def_static("or_", &S::or_, py::arg("signals"), docs::PointSegmentSignal_or_)
        .def("at", &S::at, py::arg("t"), docs::PointSegmentSignal_at)
        .def_static("combine", &S::combine, py::arg("op"), py::arg("signals"),
                    docs::PointSegmentSignal_combine)
        .def("find_intervals", &S::find_intervals, py::arg("match") = true_value<V>(),
             docs::PointSegmentSignal_find_intervals)
        .def("find_last", &aux_find_last<V>, py::arg("match") = true_value<V>(),
             docs::PointSegmentSignal_find_last)
        .def("not_", &S::not_, docs::PointSegmentSignal_not_)
        .def("set", &S::set, py::arg("I"), py::arg("value"), docs::PointSegmentSignal_set)
        .def("until", &S::until, py::arg("I"), py::arg("rhs"), docs::PointSegmentSignal_until)
        .def("__invert__", &S::operator~)
        .def("__and__", &S::operator&, py::is_operator())
        .def("__or__", &S::operator|, py::is_operator())
        .def("__eq__", &S::operator==, py::is_operator())
        .def("__ne__", [](const S &a, const S &b) { return !(a == b); }, py::is_operator());
    // the members of one value type
    if constexpr (std::same_as<V, bool>) {
        cls.def("cut_at_first_falling_edge", &S::cut_at_first_falling_edge,
                docs::PointSegmentSignal_cut_at_first_falling_edge);
    } else if constexpr (std::same_as<V, Kleene>) {
        cls.def_static("from_bool_signal", &S::from_bool_signal, py::arg("b"),
                       docs::PointSegmentSignal_from_bool_signal)
            .def("to_bool_signal", &S::to_bool_signal, py::arg("map_unknown_to") = py::none(),
                 docs::PointSegmentSignal_to_bool_signal);
    } else {
        cls.def_static("from_kleene_signal", &S::from_kleene_signal, py::arg("k"),
                       docs::PointSegmentSignal_from_kleene_signal)
            .def("conclusive_interval", &S::conclusive_interval, py::arg("ignore"),
                 docs::PointSegmentSignal_conclusive_interval)
            .def("merge", &S::merge, py::arg("other"), docs::PointSegmentSignal_merge)
            .def("to_kleene_signal", &S::to_kleene_signal,
                 py::arg("map_inconclusive_to") = py::none(),
                 docs::PointSegmentSignal_to_kleene_signal);
    }
}

/// The members of a finite signal of the values V.
template <TruthValue V>
void aux_finite_signal(py::module_ &m, const char *name, const char *doc) {
    using S = FiniteSignal<V>;
    py::class_<S>(m, name, doc)
        .def(py::init<std::vector<double>, std::vector<V>>(), py::arg("time"), py::arg("value"))
        .def_static("indicator", &S::indicator, py::arg("dur"), py::arg("I"),
                    py::arg("val") = true_value<V>(), docs::FiniteSignal_indicator)
        .def_property_readonly("time", &S::time, docs::FiniteSignal_time)
        .def_property_readonly("value", &S::value, docs::FiniteSignal_value)
        .def_property_readonly("duration", &S::duration, docs::FiniteSignal_duration)
        .def("not_", &S::not_, docs::FiniteSignal_not_)
        .def("and_", &S::and_, py::arg("other"), docs::FiniteSignal_and_)
        .def("or_", &S::or_, py::arg("other"), docs::FiniteSignal_or_)
        .def("at", &S::at, py::arg("t"), docs::FiniteSignal_at)
        .def_static("combine", &S::combine, py::arg("op"), py::arg("lhs"), py::arg("rhs"),
                    docs::FiniteSignal_combine)
        .def("cutoff", &S::cutoff, py::arg("dur"), docs::FiniteSignal_cutoff)
        .def("find_intervals", &S::find_intervals, py::arg("cond"),
             docs::FiniteSignal_find_intervals)
        .def("max", &S::max, py::arg("I"), docs::FiniteSignal_max)
        .def("set", &S::set, py::arg("I"), py::arg("value"), docs::FiniteSignal_set)
        .def("until", &S::until, py::arg("I"), py::arg("rhs"), py::arg("low") = false_value<V>(),
             py::arg("up") = true_value<V>(), docs::FiniteSignal_until)
        .def("__invert__", &S::operator~)
        .def("__and__", &S::operator&, py::is_operator())
        .def("__or__", &S::operator|, py::is_operator());
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The truth values and the logic signals.
void bind_signals(py::module_ &m) {
    // Kleene and FourValued -----------------------------------------------------------------------

    py::enum_<Kleene> kleene(m, "Kleene", docs::Kleene);
    kleene.value("false_", Kleene::false_)
        .value("unknown", Kleene::unknown)
        .value("true_", Kleene::true_);
    aux_truth_value(kleene, &kleene::from_bool,
                    {docs::and__Kleene_Kleene, docs::or__Kleene_Kleene, docs::not__Kleene,
                     docs::kleene_from_bool});
    py::enum_<FourValued> four(m, "FourValued", docs::FourValued);
    four.value("false_", FourValued::false_)
        .value("unknown", FourValued::unknown)
        .value("inconclusive", FourValued::inconclusive)
        .value("true_", FourValued::true_);
    aux_truth_value(four, &four_valued::from_bool,
                    {docs::and__FourValued_FourValued, docs::or__FourValued_FourValued,
                     docs::not__FourValued, docs::four_valued_from_bool});
    four.def_static("from_kleene", &from_kleene, py::arg("k"), docs::from_kleene);


    // PointSegmentSignal --------------------------------------------------------------------------

    {
        py::class_<PointSegmentSignal<bool>> cls(m, "PointSegmentSignal", docs::PointSegmentSignal);
        aux_signal(cls);
        cls.def("isequal", &PointSegmentSignal<bool>::isequal, py::arg("other"),
                py::arg("tol") = py::none(), docs::PointSegmentSignal_isequal);
    }
    {
        py::class_<KleeneSignal> cls(m, "KleeneSignal", docs::PointSegmentSignal);
        aux_signal(cls);
        cls.def("isequal", &KleeneSignal::isequal, py::arg("other"), py::arg("tol") = py::none(),
                docs::PointSegmentSignal_isequal);
    }
    {
        py::class_<FourValuedSignal> cls(m, "FourValuedSignal", docs::PointSegmentSignal);
        aux_signal(cls);
        cls.def("isequal", &FourValuedSignal::isequal, py::arg("other"),
                py::arg("tol") = py::none(), docs::PointSegmentSignal_isequal);
    }


    // FiniteSignal and FiniteKleeneSignal ---------------------------------------------------------

    aux_finite_signal<bool>(m, "FiniteSignal", docs::FiniteSignal);
    aux_finite_signal<Kleene>(m, "FiniteKleeneSignal", docs::FiniteSignal);


    // TentativeKleeneSignal -----------------------------------------------------------------------

    py::class_<TentativeKleeneSignal>(m, "TentativeKleeneSignal", docs::TentativeKleeneSignal)
        .def(py::init<PointSegmentSignal<bool>, PointSegmentSignal<bool>>(), py::arg("can_be_true"),
             py::arg("can_be_false"))
        .def_static("empty_signal", &TentativeKleeneSignal::empty_signal,
                    docs::TentativeKleeneSignal_empty_signal)
        .def_property_readonly("can_be_true", &TentativeKleeneSignal::can_be_true,
                               docs::TentativeKleeneSignal_can_be_true)
        .def_property_readonly("can_be_false", &TentativeKleeneSignal::can_be_false,
                               docs::TentativeKleeneSignal_can_be_false)
        .def("to_four_valued", &TentativeKleeneSignal::to_four_valued,
             docs::TentativeKleeneSignal_to_four_valued)
        .def("get_interval", &TentativeKleeneSignal::get_interval, py::arg("I"),
             docs::TentativeKleeneSignal_get_interval)
        .def("observe", &TentativeKleeneSignal::observe, py::arg("I"), py::arg("value"),
             docs::TentativeKleeneSignal_observe)
        .def("set_invalid", &TentativeKleeneSignal::set_invalid, py::arg("I"),
             docs::TentativeKleeneSignal_set_invalid);


    // FiniteKleeneSignalBuilder -------------------------------------------------------------------

    py::class_<FiniteKleeneSignalBuilder>(m, "FiniteKleeneSignalBuilder",
                                          docs::FiniteKleeneSignalBuilder)
        .def(py::init<double>(), py::arg("dur"))
        .def_property_readonly("possibly_true_signal",
                               &FiniteKleeneSignalBuilder::possibly_true_signal,
                               docs::FiniteKleeneSignalBuilder_possibly_true_signal)
        .def_property_readonly("possibly_false_signal",
                               &FiniteKleeneSignalBuilder::possibly_false_signal,
                               docs::FiniteKleeneSignalBuilder_possibly_false_signal)
        .def("kleene_signal", &FiniteKleeneSignalBuilder::kleene_signal,
             docs::FiniteKleeneSignalBuilder_kleene_signal)
        .def("set_possibly_false", &FiniteKleeneSignalBuilder::set_possibly_false, py::arg("I"),
             docs::FiniteKleeneSignalBuilder_set_possibly_false)
        .def("set_possibly_true", &FiniteKleeneSignalBuilder::set_possibly_true, py::arg("I"),
             docs::FiniteKleeneSignalBuilder_set_possibly_true);
}

// NOLINTEND(clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
