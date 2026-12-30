// bind_cont_set - the Python binding of cont set
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/register_reduction.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A Python subclass of ContSet: the _impl layer calls the methods _dim, _center, ... of the
/// Python object.
class PyContSet : public ContSet {
  public:
    PyContSet() : ContSet(ClassId::custom) {}

  protected:
    std::string custom_class_name() const override {
        py::gil_scoped_acquire gil;
        return py::str(py::type::of(self()).attr("__name__"));
    }
    int64_t dim_impl() const override { return py::cast<int64_t>(call("_dim")); }
    Tensor center_impl() const override { return point_of(call("_center"), "_center"); }
    Tensor support_function_impl(const Tensor &d) const override {
        py::gil_scoped_acquire gil;
        const py::object value = call("_support_function", values(d));
        if (py::isinstance<py::float_>(value) || py::isinstance<py::int_>(value)) {
            return Tensor::like(d, {py::cast<double>(value)}, Shape{});
        }
        return tensor_of(value, "_support_function");
    }
    Interval interval_impl() const override { return py::cast<Interval>(call("_interval")); }
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override {
        py::gil_scoped_acquire gil;
        // a random point of a set implemented in Python
        return tensor_of(
            call("_rand_point", num_samples, py::cast(&rng, py::return_value_policy::reference)),
            "_rand_point");
    }
    Set project_impl(const std::vector<int64_t> &dims) const override {
        py::gil_scoped_acquire gil;
        return set_of(call("_project", dims));
    }
    // the vertices come from the Python subclass, an array (..., p, n)
    Tensor vertices_impl() const override {
        py::gil_scoped_acquire gil;
        return tensor_of(call("_vertices"), "_vertices");
    }
    Record record_impl() const override {
        py::gil_scoped_acquire gil;
        const py::function f = py::get_override(static_cast<const ContSet *>(this), "_display");
        // the summary: the subclass's _display, else the dimension
        return {.type = class_name(),
                .summary = f ? py::cast<std::string>(f()) : "dimension " + std::to_string(dim()),
                .printable = false};
    }

  private:
    /// The Python object of this set.
    py::handle self() const {
        return py::detail::get_object_handle(static_cast<const ContSet *>(this),
                                             py::detail::get_type_info(typeid(ContSet)));
    }
    /// The Python method `name`, which the subclass must define.
    template <class... A>
    py::object call(const char *name, A &&...args) const {
        py::gil_scoped_acquire gil;
        const py::function f = py::get_override(static_cast<const ContSet *>(this), name);
        if (!f) {
            CORA_FAIL(Error::not_supported, class_name() + " does not define " + name +
                                                "; a subclass of cora.sets.ContSet implements it");
        }
        return f(std::forward<A>(args)...);
    }
};

/// A binary operation of two Python sets through the registry, as the object of its class.
template <Set (*Op)(const ContSet &, const ContSet &)>
py::object binary(const py::object &S1, const py::object &S2) {
    return object_of(Op(set_of(S1), set_of(S2)));
}

/// The Python function `contains`.
auto aux_contains(const py::object &S1, const py::object &S2, Tol tol) {
    return contains(set_of(S1), set_of(S2), tol);
}

/// The Python function `is_intersecting`.
auto aux_is_intersecting(const py::object &S1, const py::object &S2, Tol tol) {
    return is_intersecting(set_of(S1), set_of(S2), tol);
}

/// The Python function `isequal`.
auto aux_isequal(const py::object &S1, const py::object &S2, Tol tol) {
    return isequal(set_of(S1), set_of(S2), tol);
}

/// The Python function `binary_pairs`.
auto aux_binary_pairs() {
    py::list out;
    for (const BinaryPair &p : binary_pairs()) {
        out.append(py::make_tuple(binary_op_name(p.op), p.left, p.right));
    }
    // the pairs as (op, left, right) tuples
    return out;
}

/// The Python function `register_binary`.
auto aux_register_binary(const std::string &op, const py::type &left, const py::type &right,
                         const py::function &f) {
    const std::shared_ptr<py::object> fn = kept_function(f);
    const BinaryOp o = binary_op(op);
    const std::string l = py::str(left.attr("__name__")), r = py::str(right.attr("__name__"));
    const auto ref = [](const ContSet &S) {
        return py::cast(&S, py::return_value_policy::reference);
    };
    if (o == BinaryOp::contains || o == BinaryOp::is_intersecting || o == BinaryOp::isequal) {
        register_binary(o, l, r,
                        PredicateFunction([fn, ref](const ContSet &S1, const ContSet &S2, Tol tol) {
                            py::gil_scoped_acquire gil;
                            // a Python function always gets a number: the repository tolerance
                            return py::cast<bool>((*fn)(ref(S1), ref(S2), resolve_tol(tol)));
                        }));
    } else {
        register_binary(o, l, r, SetFunction([fn, ref](const ContSet &S1, const ContSet &S2) {
                            py::gil_scoped_acquire gil;
                            return set_of((*fn)(ref(S1), ref(S2)));
                        }));
    }
}

/// The Python function `_register_reduction`: a function of (Z, order) as an order reduction.
void aux_register_reduction(const std::string &name, const py::function &f,
                            const std::string &description, const std::string &source,
                            bool replace) {
    const std::shared_ptr<py::object> fn = kept_function(f);
    // its result has to be a zonotope
    const auto run = [fn, name](const Zonotope &Z, int order) {
        py::gil_scoped_acquire gil;
        const py::object reduced = (*fn)(Z, order);
        if (!py::isinstance<Zonotope>(reduced)) {
            CORA_FAIL(Error::wrong_value, "the reduction '" + name +
                                              "' has to return a Zonotope, "
                                              "got " +
                                              std::string(py::repr(py::type::of(reduced))));
        }
        return py::cast<Zonotope>(reduced);
    };
    register_reduction(name, run, {description, {}, source, "Python", ""}, replace);
}

/// The functions of the registry, and registering a pair or a reduction from Python.
void bind_registry(py::module_ &m) {
    // Binary operations ---------------------------------------------------------------------------

    m.def("plus", &binary<&plus>, py::arg("S1"), py::arg("S2"), docs::plus_Expr_Expr);
    m.def("intersect", &binary<&intersect>, py::arg("S1"), py::arg("S2"), docs::intersect);
    m.def("unite", &binary<&unite>, py::arg("S1"), py::arg("S2"), docs::unite);
    m.def("convex_hull", &binary<&convex_hull>, py::arg("S1"), py::arg("S2"), docs::convex_hull);
    m.def("cart_prod", &binary<&cart_prod>, py::arg("S1"), py::arg("S2"), docs::cart_prod);
    m.def("contains", &aux_contains, py::arg("S1"), py::arg("S2"), py::arg("tol") = py::none(),
          docs::contains);
    m.def("is_intersecting", &aux_is_intersecting, py::arg("S1"), py::arg("S2"),
          py::arg("tol") = py::none(), docs::is_intersecting);
    m.def("isequal", &aux_isequal, py::arg("S1"), py::arg("S2"), py::arg("tol") = py::none(),
          docs::isequal_ContSet_ContSet_Tol);
    m.def("binary_pairs", &aux_binary_pairs, docs::binary_pairs);
    m.def("register_binary", &aux_register_binary, py::arg("op"), py::arg("left"), py::arg("right"),
          py::arg("f"), docs::register_binary_BinaryOp_string_string_SetFunction);
    m.def("_register_reduction", &aux_register_reduction, py::arg("name"), py::arg("function"),
          py::arg("description"), py::arg("source"), py::arg("replace"),
          "Stores an order reduction of Python in the registry");
}

Tensor::Norm norm_of(const py::object &type);

/// The norm of a Python value: 1, 2, inf or "fro".
Tensor::Norm norm_of(const py::object &type) {
    if (py::isinstance<py::str>(type)) {
        if (py::cast<std::string>(type) == "fro") {
            return Tensor::Norm::fro;
        }
    } else if (is_number(type)) {
        const double p = py::cast<double>(type);
        if (p == 1) {
            return Tensor::Norm::one;
        }
        if (p == 2) {
            return Tensor::Norm::two;
        }
        if (std::isinf(p) && p > 0) {
            return Tensor::Norm::inf;
        }
    }
    CORA_FAIL(Error::wrong_value, "the norm type must be 1, 2, inf or 'fro'");
}

/// The Python function `generate_random`.
auto aux_generate_random(cora::Rng &rng, std::optional<int64_t> dimension,
                         const std::optional<std::vector<std::string>> &admissible) {
    return object_of(admissible ? ContSet::generate_random(rng, dimension, *admissible)
                                : ContSet::generate_random(rng, dimension));
}

/// ContSet `support_function` for Python.
auto aux_cont_set_support_function(const ContSet &S, const py::object &d, const std::string &type) {
    return values(S.support_function(point_of(d, "the direction"), type));
}

/// ContSet `support_function_range` for Python.
auto aux_cont_set_support_function_range(const ContSet &S, const py::object &d) {
    return S.support_function_range(point_of(d, "the direction"));
}

/// ContSet `support_vector` for Python.
auto aux_cont_set_support_vector(const ContSet &S, const py::object &d, const std::string &type) {
    return S.support_vector(point_of(d, "the direction"), type);
}

/// SupportVector `factors` for Python.
py::object aux_support_vector_factors(const SupportVector &best) {
    return best.factors ? py::object(values(*best.factors)) : py::none();
}

/// ContSet `rand_point` for Python: a number of points, or "all" extreme ones.
auto aux_cont_set_rand_point(const ContSet &S,
                             const std::variant<int64_t, std::string> &num_samples,
                             const std::optional<std::string> &type,
                             std::optional<std::reference_wrapper<cora::Rng>> rng) {
    if (const auto *all = std::get_if<std::string>(&num_samples)) {
        return values(S.rand_point(*all, type.value_or("extreme")));
    }
    cora::Rng fresh(kSeed);
    return values(S.rand_point(std::get<int64_t>(num_samples), type.value_or("standard"),
                               rng ? rng->get() : fresh));
}

/// ContSet `rand_point_gaussian` for Python.
auto aux_cont_set_rand_point_gaussian(const ContSet &S, int64_t num_samples, double probability,
                                      std::optional<std::reference_wrapper<cora::Rng>> rng) {
    return values(rng ? S.rand_point_gaussian(num_samples, probability, rng->get())
                      : S.rand_point_gaussian(num_samples, probability));
}

/// ContSet `representsa_as` for Python: None if the set is not of the kind.
py::object aux_cont_set_representsa_as(const ContSet &S, const std::string &type, Tol tol) {
    const std::optional<Set> out = S.representsa_as(type, tol);
    return out ? object_of(*out) : py::none();
}

/// ContSet `project` for Python.
auto aux_cont_set_project(const ContSet &S, const std::vector<int64_t> &dims) {
    return object_of(S.project(dims));
}

/// ContSet `lift` for Python.
auto aux_cont_set_lift(const ContSet &S, int64_t N,
                       const std::optional<std::vector<int64_t>> &proj) {
    return object_of(S.lift(N, proj));
}

/// ContSet `volume` for Python.
auto aux_cont_set_volume(const ContSet &S, const std::string &method, int order) {
    return values(S.volume(method, order));
}

/// ContSet `boundary_point` for Python.
auto aux_cont_set_boundary_point(const ContSet &S, const py::object &dir, const py::object &start) {
    const std::optional<Tensor> from =
        start.is_none() ? std::nullopt : std::optional<Tensor>(point_of(start, "the start point"));
    return values(S.boundary_point(point_of(dir, "the direction"), from));
}

/// ContSet `norm` for Python.
auto aux_cont_set_norm(const ContSet &S, const py::object &type, const std::string &method) {
    // the norm bound
    return values(S.norm(norm_of(type), method));
}

/// ContSet `linear_map` for Python.
auto aux_cont_set_linear_map(const ContSet &S, const py::object &M) {
    return object_of(S.linear_map(tensor_of(M, "the matrix")));
}

/// ContSet `enlarge` for Python.
auto aux_cont_set_enlarge(const ContSet &S, const py::object &factor) {
    // enlarge by a number or per dimension
    if (is_number(factor)) {
        return object_of(S.enlarge(py::cast<double>(factor)));
    }
    return object_of(S.enlarge(point_of(factor, "the factor")));
}

/// ContSet `minus` for Python.
auto aux_cont_set_minus(const ContSet &S, const py::object &p) {
    return object_of(S.minus(point_of(p, "the vector")));
}

/// ContSet `times` for Python.
auto aux_cont_set_times(const ContSet &S, const py::object &factor) {
    if (is_number(factor)) {
        return object_of(S.times(py::cast<double>(factor)));
    }
    return object_of(S.times(point_of(factor, "the factor")));
}

/// ContSet `compact` for Python.
auto aux_cont_set_compact(const ContSet &S, const std::optional<std::string> &method, Tol tol) {
    // compact with an optional method
    return object_of(S.compact(method, tol));
}

/// ContSet `mink_diff` for Python.
auto aux_cont_set_mink_diff(const ContSet &S, const py::object &S2,
                            const std::optional<std::string> &method) {
    return object_of(S.mink_diff(set_of(S2), method));
}

/// ContSet `decompose` for Python.
auto aux_cont_set_decompose(const ContSet &S, const std::vector<std::array<int64_t, 2>> &blocks) {
    py::list parts;
    // the parts of a decomposition
    for (const Set &part : S.decompose(blocks)) {
        parts.append(object_of(part));
    }
    return parts;
}

/// ContSet `project_high_dim` for Python.
auto aux_cont_set_project_high_dim(const ContSet &S, int64_t N, const std::vector<int64_t> &proj) {
    return object_of(S.project_high_dim(N, proj));
}

/// ContSet `project_on_hyperplane` for Python.
auto aux_cont_set_project_on_hyperplane(const ContSet &S, const py::object &c,
                                        const py::object &d) {
    const Tensor normal = point_of(c, "the normal");
    const Tensor offset =
        is_number(d) ? normal.full_like(Shape{}, py::cast<double>(d)) : point_of(d, "the offset");

    // the projection onto a hyperplane
    return object_of(S.project_on_hyperplane(normal, offset));
}

/// ContSet `__eq__` for Python.
py::object aux_cont_set_eq(const py::object &S1, const py::object &S2) {
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return py::cast(eq(set_of(S1), set_of(S2)));
}

/// ContSet `__ne__` for Python.
py::object aux_cont_set_ne(const py::object &S1, const py::object &S2) {
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return py::cast(ne(set_of(S1), set_of(S2)));
}

/// ContSet `__add__` for Python.
py::object aux_cont_set_add(const py::object &S1, const py::object &S2) {
    // operators with other sets
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return binary<&plus>(S1, S2);
}

/// ContSet `__and__` for Python.
py::object aux_cont_set_and(const py::object &S1, const py::object &S2) {
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return binary<&intersect>(S1, S2);
}

/// ContSet `__or__` for Python.
py::object aux_cont_set_or(const py::object &S1, const py::object &S2) {
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return binary<&unite>(S1, S2);
}

/// ContSet `__contains__` for Python.
auto aux_cont_set_contains(const py::object &S1, const py::object &S2) {
    if (py::isinstance<ContSet>(S2)) {
        return contains(set_of(S1), set_of(S2));
    }
    // a point (or several) is tested by the class of the first set: all of them in
    return set_of(S1)->contains(point_of(S2, "the points")).all();
}

/// ContSet `__le__` for Python.
py::object aux_cont_set_le(const py::object &S1, const py::object &S2) {
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return py::cast(contains(set_of(S2), set_of(S1)));
}

/// ContSet `__ge__` for Python.
py::object aux_cont_set_ge(const py::object &S1, const py::object &S2) {
    if (!py::isinstance<ContSet>(S2)) {
        return not_implemented();
    }
    return py::cast(contains(set_of(S1), set_of(S2)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// What every set has; bound on the base class, so any set works wherever a set is expected,
/// including the operators between sets of any classes (through the registry).
void bind_cont_set(py::module_ &m) {
    // Functions -----------------------------------------------------------------------------------

    m.def("generate_random", &aux_generate_random, py::arg("rng"),
          py::arg("dimension") = py::none(), py::arg("admissible") = py::none(),
          docs::generate_random);


    // SupportVector -------------------------------------------------------------------------------

    py::class_<SupportVector>(m, "SupportVector", docs::SupportVector)
        .def_property_readonly(
            "value", [](const SupportVector &s) { return values(s.value); },
            docs::SupportVector_value)
        .def_property_readonly(
            "x", [](const SupportVector &s) { return values(s.x); }, docs::SupportVector_x)
        .def_property_readonly("factors", &aux_support_vector_factors, docs::SupportVector_factors);


    // ContSet -------------------------------------------------------------------------------------

    py::class_<ContSet, PyContSet> cls(m, "ContSet", docs::ContSet);
    cls.def(py::init<>())
        .def_property_readonly("dim", &ContSet::dim, docs::ContSet_dim)
        .def_property_readonly(
            "center", [](const ContSet &S) { return values(S.center()); }, docs::ContSet_center)
        .def_property_readonly("class_name", &ContSet::class_name, docs::ContSet_class_name)
        .def("support_function", &aux_cont_set_support_function, py::arg("d"),
             py::arg("type") = "upper", docs::ContSet_support_function)
        .def("support_function_range", &aux_cont_set_support_function_range, py::arg("d"),
             docs::ContSet_support_function_range)
        .def("support_vector", &aux_cont_set_support_vector, py::arg("d"),
             py::arg("type") = "upper", docs::ContSet_support_vector)
        .def("interval", &ContSet::interval, docs::ContSet_interval)
        .def("rand_point", &aux_cont_set_rand_point, py::arg("num_samples") = 1,
             py::arg("type") = py::none(), py::arg("rng") = py::none(),
             docs::ContSet_rand_point_int64t_string_Rng)
        .def("rand_point_gaussian", &aux_cont_set_rand_point_gaussian, py::arg("num_samples") = 1,
             py::arg("probability") = 0.7, py::arg("rng") = py::none(),
             docs::ContSet_rand_point_gaussian_int64t_double_Rng)
        .def("project", &aux_cont_set_project, py::arg("dims"), docs::ContSet_project)
        .def(
            "vertices", [](const ContSet &S) { return values(S.vertices()); },
            docs::ContSet_vertices)
        .def("is_bounded", &ContSet::is_bounded, docs::ContSet_is_bounded)
        .def("volume", &aux_cont_set_volume, py::arg("method") = "exact", py::arg("order") = 5,
             docs::ContSet_volume)
        .def("representsa", &ContSet::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::ContSet_representsa)
        .def("representsa_as", &aux_cont_set_representsa_as, py::arg("type"),
             py::arg("tol") = py::none(), docs::ContSet_representsa_as)
        .def("boundary_point", &aux_cont_set_boundary_point, py::arg("dir"),
             py::arg("start") = py::none(), docs::ContSet_boundary_point)
        .def("is_full_dim", &ContSet::is_full_dim, py::arg("tol") = py::none(),
             docs::ContSet_is_full_dim)
        .def("lift", &aux_cont_set_lift, py::arg("N"), py::arg("proj") = py::none(),
             docs::ContSet_lift)
        .def("norm", &aux_cont_set_norm, py::arg("type") = 2, py::arg("method") = "ub",
             docs::ContSet_norm)
        .def(
            "enclose", [](const ContSet &S, const ContSet &S2) { return object_of(S.enclose(S2)); },
            py::arg("S2"), docs::ContSet_enclose)
        .def(
            "reduce", [](const ContSet &S, int order) { return object_of(S.reduce(order)); },
            py::arg("order") = 1, docs::ContSet_reduce)
        .def("linear_map", &aux_cont_set_linear_map, py::arg("M"), docs::ContSet_linear_map)
        .def("enlarge", &aux_cont_set_enlarge, py::arg("factor"), docs::ContSet_enlarge_Tensor)
        .def("minus", &aux_cont_set_minus, py::arg("p"), docs::ContSet_minus_Tensor)
        .def("times", &aux_cont_set_times, py::arg("factor"), docs::ContSet_times_Tensor)
        .def("compact", &aux_cont_set_compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), docs::ContSet_compact)
        .def(
            "__neg__", [](const ContSet &S) { return object_of(S.uminus()); }, "-S")
        .def(
            "__pos__", [](const ContSet &S) { return object_of(S.uplus()); }, "S itself")
        .def("mink_diff", &aux_cont_set_mink_diff, py::arg("S2"), py::arg("method") = py::none(),
             docs::ContSet_mink_diff)
        .def("decompose", &aux_cont_set_decompose, py::arg("blocks"), docs::ContSet_decompose)
        .def("project_high_dim", &aux_cont_set_project_high_dim, py::arg("N"), py::arg("proj"),
             docs::ContSet_project_high_dim)
        .def("project_on_hyperplane", &aux_cont_set_project_on_hyperplane, py::arg("c"),
             py::arg("d"), docs::ContSet_project_on_hyperplane)
        .def("__eq__", &aux_cont_set_eq)
        .def("__ne__", &aux_cont_set_ne)
        .def("display", &ContSet::display, docs::ContSet_display)
        .def("__add__", &aux_cont_set_add)
        .def("__and__", &aux_cont_set_and)
        .def("__or__", &aux_cont_set_or)
        .def("__contains__", &aux_cont_set_contains)
        .def("__le__", &aux_cont_set_le)
        .def("__ge__", &aux_cont_set_ge);
    def_display(cls);
    bind_registry(m);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
