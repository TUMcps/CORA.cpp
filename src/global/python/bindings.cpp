// bindings - the compiled half of the `cora` Python package (`_cora`)
//
// The classes are the C++ classes, with the same names, so code reads the same in both languages
// and a batch lives in the object, not in the call. Python gets properties for what a set is
// (Z.center, Z.generators, Z.dim), operators (+, @, *, &, |, in, unary -), and keyword arguments
// for a problem and its algorithm. A Python subclass of cora.ContSet implements _dim, _center,
// _support_function, ... and then works with the checked entry points, the binary registry
// (register_binary) and plotting; an algorithm registered from Python (cora.register_algorithm)
// gets the problem checks of the built-in ones. Errors arrive as cora.errors classes, warnings
// through warnings.warn. The module holds Zonotope, Interval, EmptySet, ContSet, LinearSys,
// NonlinearSys, NeuralNetwork, Expr, ReachSet, Specification, VerifyResult, Rng, backend, checks,
// plus and register_binary.
//
// Syntax:   X0 = cora.Zonotope(c, G);   c (..., n), G (..., n, m): one set or a batch
//           sys = cora.LinearSys(A);   A (..., n, n): one system or a batch
//           R = sys.reach(initial_set=X0, t_final=2.0, alg="standard", time_step=0.1);
// See also: convert.h, the C++ headers, which document every method
//
// CORA.cpp only: the Python package has no CORA counterpart.
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

#include "global/python/convert.h"

#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/taylm/taylm.h"
#include "cora/global/oracle/empty_set.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/threads.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/train.h"
#ifdef CORACPP_TORCH // NOLINT(backend): the losses and custom passes exist only with libtorch
#include "cora/nn/train/custom_backward.h"
#include "cora/nn/train/loss.h"
#endif
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <limits>
#include <map>
#include <set>
#include <variant>


using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Errors, warnings and settings -------------------------------------------------------------------

/// cora::Error becomes the class of its identifier in cora.errors (a ValueError, ...).
void bind_errors(py::module_ &) {
    // NOLINTNEXTLINE(performance-unnecessary-value-param): pybind11 takes a function pointer
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const Error &e) {
            const py::object cls =
                py::module_::import("cora.errors").attr("BY_NAME")[Error::name(e.id())];
            PyErr_SetString(cls.ptr(), e.what());
        }
    });
    // warnings go to Python's warnings module, with the category cora.CORAWarning
    set_warning_handler([](const std::string &identifier, const std::string &message) {
        if (!Py_IsInitialized()) return;
        py::gil_scoped_acquire gil;
        const py::object category = py::module_::import("cora.errors").attr("CORAWarning");
        py::module_::import("warnings").attr("warn")(identifier + ": " + message, category, 2);
    });
}

/// A C++ scope as a Python context manager: entered by `with`, left at its end.
template <class Scope, class Arg>
struct PyScope {
    Arg arg;
    std::optional<Scope> scope;
};

template <class Scope, class Arg>
void bind_scope(py::module_ &m, const char *name, const char *doc) {
    using S = PyScope<Scope, Arg>;
    py::class_<S>(m, name, doc)
        .def(py::init([](Arg arg) { return new S{std::move(arg), std::nullopt}; }))
        .def(
            "__enter__",
            [](S &s) -> S & {
                s.scope.emplace(s.arg);
                return s;
            },
            py::return_value_policy::reference)
        .def("__exit__", [](S &s, const py::args &) { s.scope.reset(); });
}

void bind_settings(py::module_ &m) {
    // the scopes of the settings
    using Checks = PyScope<ChecksScope, bool>;
    using Backend = PyScope<BackendScope, std::string>;
    bind_scope<ChecksScope, bool>(m, "_ChecksScope", "The checks on or off in a with block");
    bind_scope<BackendScope, std::string>(m, "_BackendScope", "A backend in a with block");
    m.def(
        "checks", [](bool enabled) { return new Checks{enabled, std::nullopt}; },
        py::arg("enabled"), "with cora.checks(False): turns the input checks off in the block");
    m.def("set_checks_enabled", &set_checks_enabled, py::arg("enabled"),
          "The process default of the input checks (CORACPP_CHECKS=0 in the environment: off)");
    m.def("checks_enabled", &checks_enabled, "Whether this thread checks inputs");
    using Tolerance = PyScope<ToleranceScope, double>;
    bind_scope<ToleranceScope, double>(m, "_ToleranceScope", "A tolerance in a with block");
    m.def(
        "tolerance", [](double tol) { return new Tolerance{tol, std::nullopt}; }, py::arg("tol"),
        "with cora.tolerance(1e-10): the tol of every operation in the block that is given none");
    m.def("set_default_tolerance", &set_default_tolerance, py::arg("tol"),
          "The tolerance of threads without a cora.tolerance block (None: default_tol(dtype))");
    m.def("current_tolerance", &current_tolerance,
          "The tolerance set by a block or set_default_tolerance on this thread, else None");
    // the default tolerance of a dtype
    m.def(
        "_default_tol",
        [](const std::string &dtype) {
            return default_tol(dtype == "float32" ? DType::float32 : DType::float64);
        },
        py::arg("dtype"), "The tolerance of a dtype ('float64' or 'float32') without any override");
    m.def("set_num_threads", &set_num_threads, py::arg("n"),
          "The width of every thread pool (OpenMP, Eigen, torch); n < 1: the default (the least of "
          "the CPU quota, the affinity mask and the physical cores; CORACPP_NUM_THREADS and "
          "OMP_NUM_THREADS override it)");
    m.def("num_threads", &max_threads, "The width of the thread pools");
    m.def(
        "backend",
        [](const std::string &spec) {
#ifndef CORACPP_PYTHON_TORCH
            if (spec.rfind("torch", 0) == 0)
                CORA_FAIL(Error::install, "cora: this build of the Python package has no torch; "
                                          "use cora.backend('eigen')");
#endif
            // a new backend scope
            return new Backend{spec, std::nullopt};
        },
        py::arg("spec"),
        "with cora.backend('torch'): new arrays on 'eigen', 'torch', 'torch:cuda' in the block");
    m.def("set_default_backend", &set_default_backend, py::arg("spec"),
          "The backend of threads without a cora.backend block");
    m.def("current_backend", [] { return backend().name(); }, "The name of this thread's backend");
    using Strict = PyScope<GradientsScope, bool>;
    bind_scope<GradientsScope, bool>(m, "_GradientsScope", "Strict gradients in a with block");
    m.def(
        "strict_gradients", [](bool strict) { return new Strict{strict, std::nullopt}; },
        py::arg("strict") = true,
        "with cora.strict_gradients(): a not differentiable operation given tensors that need "
        "gradients is an error in the block, not a warning");
    m.def(
        "tensor_ops",
        [] {
            static const char *kinds[] = {"core", "derived", "fused"};
            static const char *grads[] = {"differentiable", "piecewise", "not_differentiable"};
            static const char *agree[] = {"exact", "ulp", "sum", "norm"};
            // the tensor operations with their kind and agreement
            py::list out;
            for (const OpInfo &op : tensor_ops())
                out.append(py::dict(py::arg("name") = op.name,
                                    py::arg("kind") = kinds[static_cast<int>(op.kind)],
                                    py::arg("gradient") = grads[static_cast<int>(op.gradient)],
                                    py::arg("agreement") = agree[static_cast<int>(op.agreement)],
                                    py::arg("k") = op.k, py::arg("summary") = op.summary));
            return out;
        },
        "The Tensor operations (ops.def): name, kind, gradient tag, agreement with lean, summary");
}

// Sets --------------------------------------------------------------------------------------------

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
        if (py::isinstance<py::float_>(value) || py::isinstance<py::int_>(value))
            return Tensor::like(d, {py::cast<double>(value)}, Shape{});
        return tensor_of(value, "_support_function");
    }
    Interval interval_impl() const override { return py::cast<Interval>(call("_interval")); }
    Tensor rand_point_impl(int64_t N, Rng &rng) const override {
        py::gil_scoped_acquire gil;
        // a random point of a set implemented in Python
        return tensor_of(call("_rand_point", N, py::cast(&rng, py::return_value_policy::reference)),
                         "_rand_point");
    }
    Set project_impl(const std::vector<int64_t> &dims) const override {
        py::gil_scoped_acquire gil;
        return set_of(call("_project", dims));
    }
    std::vector<Outline> vertices_impl() const override {
        py::gil_scoped_acquire gil;
        std::vector<Outline> out;
        for (const py::handle &p : call("_vertices")) {
            const auto a = py::array_t < double,
                       py::array::c_style | py::array::forcecast > ::ensure(p);
            Outline polygon;
            for (py::ssize_t i = 0; i < a.shape(0); ++i)
                polygon.push_back({a.at(i, 0), a.at(i, 1)});
            out.push_back(polygon);
        }
        return out;
    }
    // the 3-D vertices come from the Python subclass, one array per face
    std::vector<std::vector<Point3>> vertices_3d_impl() const override {
        py::gil_scoped_acquire gil;
        std::vector<std::vector<Point3>> out;
        for (const py::handle &p : call("_vertices_3d")) {
            const auto a = py::array_t < double,
                       py::array::c_style | py::array::forcecast > ::ensure(p);
            std::vector<Point3> corners;
            corners.reserve(static_cast<std::size_t>(a.shape(0)));
            for (py::ssize_t i = 0; i < a.shape(0); ++i)
                corners.push_back({a.at(i, 0), a.at(i, 1), a.at(i, 2)});
            out.push_back(corners);
        }
        return out;
    }
    std::string display_impl() const override {
        py::gil_scoped_acquire gil;
        const py::function f = py::get_override(static_cast<const ContSet *>(this), "_display");
        if (f) return py::cast<std::string>(f());
        // the default display
        return class_name() + " of dimension " + std::to_string(dim());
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
        if (!f)
            CORA_FAIL(Error::not_supported, class_name() + " does not define " + name +
                                                "; a subclass of cora.ContSet implements it");
        return f(std::forward<A>(args)...);
    }
};

/// A polygon as an (k, 2) array.
py::array_t<double> polygon_array(const Outline &polygon) {
    py::array_t<double> out({static_cast<py::ssize_t>(polygon.size()), py::ssize_t(2)});
    auto view = out.mutable_unchecked<2>();
    for (std::size_t i = 0; i < polygon.size(); ++i) {
        view(i, 0) = polygon[i][0];
        view(i, 1) = polygon[i][1];
    }
    return out;
}

/// The points of space as an (k, 3) array.
py::array_t<double> points3_array(const std::vector<Point3> &points) {
    py::array_t<double> out({static_cast<py::ssize_t>(points.size()), py::ssize_t(3)});
    auto view = out.mutable_unchecked<2>();
    for (std::size_t i = 0; i < points.size(); ++i)
        for (py::ssize_t k = 0; k < 3; ++k) view(i, k) = points[i][static_cast<std::size_t>(k)];
    return out;
}

/// Whether o is a plain number.
bool is_number(const py::handle &o) {
    return py::isinstance<py::float_>(o) || py::isinstance<py::int_>(o);
}

/// The empty members of a set of the batch shape `batch` as a numpy bool array of that shape.
py::array_t<bool> empty_mask_array(const EmptyMask &mask, const Shape &batch) {
    const std::vector<uint8_t> f = mask.flags(batch);
    py::array_t<bool> a(std::vector<py::ssize_t>(batch.begin(), batch.end()));
    std::copy(f.begin(), f.end(), a.mutable_data());
    return a;
}

/// An optional point argument (n): None stays empty, a number is a point of one coordinate (one
/// value for all).
std::optional<Tensor> optional_point(const py::object &o, const char *what) {
    if (o.is_none()) return std::nullopt;
    return point_of(o, what);
}

py::object not_implemented() { return py::reinterpret_borrow<py::object>(Py_NotImplemented); }

/// A binary operation of two Python sets through the registry, as the object of its class.
template <Set (*Op)(const ContSet &, const ContSet &)>
py::object binary(const py::object &S1, const py::object &S2) {
    return object_of(Op(set_of(S1), set_of(S2)));
}

/// The functions of the registry, and registering a pair from Python.
void bind_registry(py::module_ &m) {
    m.def("plus", &binary<&plus>, py::arg("S1"), py::arg("S2"),
          "The Minkowski sum of two sets of any classes");
    m.def("intersect", &binary<&intersect>, py::arg("S1"), py::arg("S2"),
          "The intersection (CORA's and)");
    m.def("unite", &binary<&unite>, py::arg("S1"), py::arg("S2"),
          "An enclosure of the union (CORA's or)");
    m.def("convex_hull", &binary<&convex_hull>, py::arg("S1"), py::arg("S2"),
          "An enclosure of the convex hull");
    m.def("cart_prod", &binary<&cart_prod>, py::arg("S1"), py::arg("S2"), "The Cartesian product");
    m.def(
        "contains",
        [](const py::object &S1, const py::object &S2, Tol tol) {
            return contains(set_of(S1), set_of(S2), tol);
        },
        py::arg("S1"), py::arg("S2"), py::arg("tol") = py::none(),
        "Whether S2 is a subset of S1 enlarged by tol (infinity norm); tol=None: the "
        "repository tolerance");
    // the intersection predicate of two sets
    m.def(
        "is_intersecting",
        [](const py::object &S1, const py::object &S2, Tol tol) {
            return is_intersecting(set_of(S1), set_of(S2), tol);
        },
        py::arg("S1"), py::arg("S2"), py::arg("tol") = py::none(),
        "Whether S1 and S2 intersect, up to tol (None: the repository tolerance)");
    m.def(
        "isequal",
        [](const py::object &S1, const py::object &S2, Tol tol) {
            return isequal(set_of(S1), set_of(S2), tol);
        },
        py::arg("S1"), py::arg("S2"), py::arg("tol") = py::none(),
        "Whether two sets are equal, up to tol (None: the repository tolerance)");
    m.def(
        "binary_pairs",
        [] {
            py::list out;
            for (const BinaryPair &p : binary_pairs())
                out.append(py::make_tuple(binary_op_name(p.op), p.left, p.right));
            // the pairs as (op, left, right) tuples
            return out;
        },
        "The pairs of classes each binary operation is implemented for: (op, left, right)");
    m.def(
        "register_binary",
        [](const std::string &op, const py::type &left, const py::type &right,
           const py::function &f) {
            // the function is kept alive, and freed with the GIL held
            auto fn = std::shared_ptr<py::object>(new py::object(f), [](py::object *o) {
                if (!python_alive()) {
                    o->release(); // the interpreter is gone (static destruction): leak it
                    delete o;
                    return;
                }
                py::gil_scoped_acquire gil;
                delete o;
            });
            const BinaryOp o = binary_op(op);
            const std::string l = py::str(left.attr("__name__")),
                              r = py::str(right.attr("__name__"));
            const auto ref = [](const ContSet &S) {
                return py::cast(&S, py::return_value_policy::reference);
            };
            if (o == BinaryOp::contains || o == BinaryOp::is_intersecting ||
                o == BinaryOp::isequal) {
                register_binary(
                    o, l, r,
                    PredicateFunction([fn, ref](const ContSet &S1, const ContSet &S2, Tol tol) {
                        py::gil_scoped_acquire gil;
                        // a Python function always gets a number: the repository tolerance
                        return py::cast<bool>((*fn)(ref(S1), ref(S2), resolve_tol(tol)));
                    }));
            } else {
                register_binary(o, l, r,
                                SetFunction([fn, ref](const ContSet &S1, const ContSet &S2) {
                                    py::gil_scoped_acquire gil;
                                    return set_of((*fn)(ref(S1), ref(S2)));
                                }));
            }
        },
        py::arg("op"), py::arg("left"), py::arg("right"), py::arg("f"),
        "Registers f(S1, S2) for op between the classes left and right (looked up after the "
        "built-in pairs)");
}

Tensor::Norm norm_of(const py::object &type);

/// A set, or points as the interval [p, p], as the operand of a whole space (defined below).
Set operand_set(const py::object &o);

/// What every set has; bound on the base class, so any set works wherever a set is expected,
/// including the operators between sets of any classes (through the registry).
void bind_cont_set(py::module_ &m) {
    m.def(
        "generate_random",
        [](cora::Rng &rng, std::optional<int64_t> dimension,
           const std::optional<std::vector<std::string>> &admissible) {
            return object_of(admissible ? ContSet::generate_random(rng, dimension, *admissible)
                                        : ContSet::generate_random(rng, dimension));
        },
        py::arg("rng"), py::arg("dimension") = py::none(), py::arg("admissible") = py::none(),
        "A random set of one of the admissible classes ('interval', 'zonotope'); the class's own "
        "generate_random takes its options");
    // the abstract set, to be subclassed in Python
    py::class_<ContSet, PyContSet>(m, "ContSet",
                                   "The abstract set; a Python subclass implements _dim, _center, "
                                   "_support_function, _interval, _rand_point, _project, "
                                   "_vertices, _vertices_3d")
        .def(py::init<>())
        .def_property_readonly("dim", &ContSet::dim, "The dimension n")
        .def_property_readonly(
            "center", [](const ContSet &S) { return values(S.center()); }, "The center (..., n)")
        .def_property_readonly("class_name", &ContSet::class_name,
                               "The name of the class: 'Zonotope', 'Interval', ...")
        .def(
            "support_function",
            [](const ContSet &S, const py::object &d) {
                return values(S.support_function(point_of(d, "the direction")));
            },
            py::arg("d"), "max of d'x over the set; d (..., n)")
        .def("interval", &ContSet::interval, "The interval hull")
        // the samplers
        .def(
            "rand_point",
            [](const ContSet &S, int64_t N, cora::Rng &rng, const std::string &type) {
                // a class with one sampler answers 'standard' only, as every class takes the type
                if (type != "standard")
                    CORA_FAIL(Error::not_supported,
                              "rand_point: this class samples with type 'standard' only, got '" +
                                  type + "'");
                return values(S.rand_point(N, rng));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (..., N, n); type 'standard' (Zonotope and ConZonotope "
            "have more)")
        // the projection onto some dimensions
        .def(
            "project",
            [](const ContSet &S, const std::vector<int64_t> &dims) {
                return object_of(S.project(dims));
            },
            py::arg("dims"), "The projection onto the dimensions dims (0-based)")
        .def(
            "vertices",
            [](const ContSet &S) {
                py::list polygons;
                for (const Outline &p : S.vertices()) polygons.append(polygon_array(p));
                return polygons;
            },
            "The vertices of a two-dimensional set, one (k, 2) array per batch member")
        .def(
            "vertices_3d",
            [](const ContSet &S) {
                // the corner lists of the faces
                py::list corners;
                for (const std::vector<Point3> &p : S.vertices_3d())
                    corners.append(points3_array(p));
                return corners;
            },
            "The vertices of a three-dimensional set, one (k, 3) array per batch member")
        .def("is_bounded", &ContSet::is_bounded, "Whether the set is bounded")
        .def("is_full_dim", &ContSet::is_full_dim, py::arg("tol") = py::none(),
             "Whether the set has a nonempty interior; tol=None: the repository tolerance")
        .def(
            "lift",
            [](const ContSet &S, int64_t N, const std::optional<std::vector<int64_t>> &proj) {
                return object_of(S.lift(N, proj));
            },
            py::arg("N"), py::arg("proj") = py::none(),
            "The set in N dimensions with coordinate j at position proj[j] (0-based; default "
            "0..dim-1)")
        .def(
            "norm",
            [](const ContSet &S, const py::object &type, const std::string &method) {
                // the norm bound
                return values(S.norm(norm_of(type), method));
            },
            py::arg("type") = 2, py::arg("method") = "ub",
            "An upper bound of the norm (1, 2, inf or 'fro') of the points; -inf for the empty "
            "set")
        .def(
            "enclose", [](const ContSet &S, const ContSet &S2) { return object_of(S.enclose(S2)); },
            py::arg("S2"), "A set of the class of S that encloses S and S2")
        .def(
            "reduce", [](const ContSet &S, int order) { return object_of(S.reduce(order)); },
            py::arg("order") = 1, "A set with at most order * dim generators that encloses S")
        .def(
            "linear_map",
            [](const ContSet &S, const py::object &M) {
                return object_of(S.linear_map(tensor_of(M, "the matrix")));
            },
            py::arg("M"), "The image under the matrix M (..., m, n)")
        .def(
            "enlarge",
            [](const ContSet &S, const py::object &factor) {
                // enlarge by a number or per dimension
                if (is_number(factor)) return object_of(S.enlarge(py::cast<double>(factor)));
                return object_of(S.enlarge(point_of(factor, "the factor")));
            },
            py::arg("factor"), "The set scaled about its center by a number or per dimension")
        .def(
            "minus",
            [](const ContSet &S, const py::object &p) {
                return object_of(S.minus(point_of(p, "the vector")));
            },
            py::arg("p"), "The set shifted by -p")
        .def(
            "times",
            [](const ContSet &S, const py::object &factor) {
                if (is_number(factor)) return object_of(S.times(py::cast<double>(factor)));
                return object_of(S.times(point_of(factor, "the factor")));
            },
            py::arg("factor"), "The set scaled by a number or per dimension, diag(factor) S")
        .def(
            "compact",
            [](const ContSet &S, const std::optional<std::string> &method, Tol tol) {
                // compact with an optional method
                return object_of(S.compact(method, tol));
            },
            py::arg("method") = py::none(), py::arg("tol") = py::none(),
            "The set without redundancy; a variant of the class (a zonotope: 'zeros', 'all', "
            "'aligned'); tol=None: the repository tolerance")
        .def(
            "__neg__", [](const ContSet &S) { return object_of(S.uminus()); }, "-S")
        .def(
            "__pos__", [](const ContSet &S) { return object_of(S.uplus()); }, "S itself")
        .def(
            "mink_diff",
            [](const ContSet &S, const py::object &S2, const std::optional<std::string> &method) {
                return object_of(S.mink_diff(set_of(S2), method));
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference {x | x + S2 in S}")
        .def(
            "decompose",
            [](const ContSet &S, const std::vector<std::array<int64_t, 2>> &blocks) {
                py::list parts;
                // the parts of a decomposition
                for (const Set &part : S.decompose(blocks)) parts.append(object_of(part));
                return parts;
            },
            py::arg("blocks"),
            "The projections onto blocks [first, last] of coordinates (0-based, inclusive)")
        .def(
            "project_high_dim",
            [](const ContSet &S, int64_t N, const std::vector<int64_t> &proj) {
                return object_of(S.project_high_dim(N, proj));
            },
            py::arg("N"), py::arg("proj"),
            "The set in N dimensions, coordinate j placed at proj[j]")
        .def(
            "project_on_hyperplane",
            [](const ContSet &S, const py::object &c, const py::object &d) {
                const Tensor normal = point_of(c, "the normal");
                const Tensor offset = is_number(d) ? normal.full_like(Shape{}, py::cast<double>(d))
                                                   : point_of(d, "the offset");

                // the projection onto a hyperplane
                return object_of(S.project_on_hyperplane(normal, offset));
            },
            py::arg("c"), py::arg("d"),
            "The orthogonal projection onto the hyperplane {x | c'x = d}")
        .def("__eq__",
             [](const py::object &S1, const py::object &S2) -> py::object {
                 if (!py::isinstance<ContSet>(S2)) return not_implemented();
                 return py::cast(eq(set_of(S1), set_of(S2)));
             })
        .def("__ne__",
             [](const py::object &S1, const py::object &S2) -> py::object {
                 if (!py::isinstance<ContSet>(S2)) return not_implemented();
                 return py::cast(ne(set_of(S1), set_of(S2)));
             })
        .def("display", &ContSet::display,
             "The text that `print(S)` shows, as CORA displays the set")
        .def("__repr__", &ContSet::display)
        .def("__str__", &ContSet::display)
        .def("__add__",
             [](const py::object &S1, const py::object &S2) -> py::object {
                 // operators with other sets
                 if (!py::isinstance<ContSet>(S2)) return not_implemented();
                 return binary<&plus>(S1, S2);
             })
        .def("__and__",
             [](const py::object &S1, const py::object &S2) -> py::object {
                 if (!py::isinstance<ContSet>(S2)) return not_implemented();
                 return binary<&intersect>(S1, S2);
             })
        .def("__or__",
             [](const py::object &S1, const py::object &S2) -> py::object {
                 if (!py::isinstance<ContSet>(S2)) return not_implemented();
                 return binary<&unite>(S1, S2);
             })
        .def(
            "__contains__",
            [](const py::object &S1, const py::object &S2) {
                if (py::isinstance<ContSet>(S2)) return contains(set_of(S1), set_of(S2));
                // a point is tested by the class of the first set
                if (py::isinstance<Interval>(S1))
                    return py::cast<const Interval &>(S1).contains(point_of(S2, "the point")).all();
                // a zonotope answers a mask: one flag per point
                if (py::isinstance<Zonotope>(S1))
                    return py::cast<const Zonotope &>(S1)
                        .contains(point_of(S2, "the points"))
                        .all();
                // contains dispatches on the class of the first set
                if (py::isinstance<ConZonotope>(S1))
                    return py::cast<const ConZonotope &>(S1).contains(point_of(S2, "the points"));
                if (py::isinstance<ZonoBundle>(S1))
                    return py::cast<const ZonoBundle &>(S1).contains(point_of(S2, "the points"));
                if (py::isinstance<Polytope>(S1))
                    return py::cast<const Polytope &>(S1).contains(point_of(S2, "the points"));
                if (py::isinstance<Ellipsoid>(S1))
                    return py::cast<const Ellipsoid &>(S1)
                        .contains(point_of(S2, "the points"))
                        .all();
                // the batch tests answer all() of the mask
                if (py::isinstance<Capsule>(S1))
                    return py::cast<const Capsule &>(S1).contains(point_of(S2, "the points")).all();
                if (py::isinstance<EmptySet>(S1))
                    return py::cast<const EmptySet &>(S1).contains(point_of(S2, "the points"));
                if (py::isinstance<Fullspace>(S1))
                    return py::cast<const Fullspace &>(S1).contains(operand_set(S2).get());
                CORA_FAIL(
                    Error::not_supported,
                    "point containment is implemented for intervals, zonotopes, constrained "
                    "zonotopes, zonotope bundles, polytopes, ellipsoids, capsules and the empty "
                    "set and the whole space only");
            })
        // A <= B is B.contains(A), A >= B is A.contains(B) (a class with its own <= keeps it)
        .def("__le__",
             [](const py::object &S1, const py::object &S2) -> py::object {
                 if (!py::isinstance<ContSet>(S2)) return not_implemented();
                 return py::cast(contains(set_of(S2), set_of(S1)));
             })
        .def("__ge__", [](const py::object &S1, const py::object &S2) -> py::object {
            if (!py::isinstance<ContSet>(S2)) return not_implemented();
            return py::cast(contains(set_of(S1), set_of(S2)));
        });
    bind_registry(m);
}

/// The matrices of a Python list of arrays, for quad_map.
std::vector<Tensor> matrix_list_of(const py::list &Q) {
    std::vector<Tensor> out;
    for (const py::handle &M : Q) out.push_back(tensor_of(M, "a matrix of Q"));
    return out;
}

/// A Python number or array as the operand of a box: a number is one entry, else as it is.
Tensor operand(const Interval &I, const py::object &o, const char *what) {
    if (is_number(o)) return I.inf().full_like({1}, py::cast<double>(o));
    return point_of(o, what);
}

/// The norm of a Python value: 1, 2, inf or "fro".
Tensor::Norm norm_of(const py::object &type) {
    if (py::isinstance<py::str>(type)) {
        if (py::cast<std::string>(type) == "fro") return Tensor::Norm::fro;
    } else if (is_number(type)) {
        const double p = py::cast<double>(type);
        if (p == 1) return Tensor::Norm::one;
        if (p == 2) return Tensor::Norm::two;
        if (std::isinf(p) && p > 0) return Tensor::Norm::inf;
    }
    CORA_FAIL(Error::wrong_value, "cora: the norm type must be 1, 2, inf or 'fro'");
}

/// A set, or points as the interval [p, p], as the operand of a whole space.
Set operand_set(const py::object &o) {
    if (py::isinstance<ContSet>(o)) return set_of(o);
    const Tensor p = point_of(o, "the point");
    return Set(Interval(p, p));
}

void bind_fullspace(py::module_ &m) {
    py::class_<Fullspace, ContSet>(m, "Fullspace", "The whole space R^n.")
        .def(py::init<int64_t>(), py::arg("n"), "R^n, n >= 0")
        .def_static("inf", &Fullspace::inf, py::arg("n"), "R^n (CORA's fullspace.Inf)")
        .def("box", &Fullspace::box, "The smallest box around the set: the set itself")
        .def(
            "intersect",
            [](const Fullspace &F, const py::object &S) {
                return object_of(F.intersect(set_of(S)));
            },
            py::arg("S"), "The intersection with a set: that set")
        .def(
            "plus",
            [](const Fullspace &F, const py::object &S) {
                // the sum with the whole space
                return object_of(F.plus(operand_set(S).get()));
            },
            py::arg("S"),
            "The Minkowski sum with a set or a point: the whole space, the empty set for an empty "
            "S")
        .def(
            "convex_hull",
            [](const Fullspace &F, const py::object &S) { return F.convex_hull(set_of(S).get()); },
            py::arg("S"), "The convex hull with a set: the whole space")
        // the queries take points or boxes
        .def(
            "contains",
            [](const Fullspace &F, const py::object &S, const std::string &method, Tol tol) {
                return F.contains(operand_set(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the set contains S: always")
        // the box of any set decides the intersection
        .def(
            "is_intersecting",
            [](const Fullspace &F, const py::object &S, const std::string &method, Tol tol) {
                // the whole space meets every set unless it is empty
                return F.is_intersecting(operand_set(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the set meets S: unless S is empty")
        .def(
            "isequal",
            [](const Fullspace &F, const py::object &S, Tol tol) {
                return F.isequal(operand_set(S).get(), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether S is the whole space of the same dimension")
        .def("is_bounded", &Fullspace::is_bounded, "Whether the set is bounded: only in R^0")
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Fullspace::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), "The whole space of the dimension of the points (N, n)")
        .def("project_high_dim", &Fullspace::project_high_dim, py::arg("N"), py::arg("proj"),
             "The whole space again, for N = dim; any other N is refused (CORA: not_defined)")
        // a random set of the whole space
        .def_static("generate_random", &Fullspace::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(),
                    "The whole space of the dimension, or of a random one in 1..10")
        .def("ball_radius", &Fullspace::ball_radius,
             "The radius of the smallest ball around it: Inf")
        .def("volume", &Fullspace::volume, "The volume: Inf")
        .def("complement", &Fullspace::complement, "The complement: the empty set")
        .def("representsa", &Fullspace::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the set is also a set of CORA's type: 'interval', 'convexSet', 'fullspace'")
        .def(
            "linear_map",
            [](const Fullspace &F, const py::object &M) {
                if (py::isinstance<Interval>(M))
                    return object_of(F.linear_map(py::cast<Interval>(M)));
                return object_of(F.linear_map(tensor_of(M, "the matrix")));
            },
            py::arg("M"), "The image under a matrix, an enclosure when M lacks full row rank");
}

/// The intervals of a list whose items are intervals or points (arrays, as point intervals).
std::vector<Interval> intervals_of(const py::list &items) {
    std::vector<Interval> Is;
    for (const py::handle &item : items) {
        if (py::isinstance<Interval>(item)) {
            Is.push_back(py::cast<Interval>(item));
        } else {
            const Tensor p = point_of(item, "the number");
            Is.emplace_back(p, p);
        }
    }
    return Is;
}

void bind_interval(py::module_ &m) {
    py::class_<Interval, ContSet>(m, "Interval",
                                  "A box, or a matrix of intervals: inf <= x <= sup.")
        .def(py::init([](const Array &inf, const Array &sup) {
                 // a box from its bounds
                 return Interval(point_of(inf, "inf"), point_of(sup, "sup"));
             }),
             py::arg("inf"), py::arg("sup"), "The box of the vectors inf <= sup (..., n)")
        .def_static(
            "matrix",
            [](const Array &inf, const Array &sup) {
                return Interval::matrix(tensor_of(inf, "inf"), tensor_of(sup, "sup"));
            },
            py::arg("inf"), py::arg("sup"), "An interval matrix: bounds (..., r, c)")
        .def_static("stack", &Interval::stack, py::arg("intervals"),
                    "A batch of intervals as one; the batch is the leading dimension")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const py::object &max_radius) {
                // a random box
                std::optional<Tensor> c, r;
                if (!center.is_none()) c = point_of(center, "center");
                if (!max_radius.is_none()) r = point_of(max_radius, "max_radius");
                return Interval::generate_random(rng, dimension, c, r);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("max_radius") = py::none(),
            "A random box: the dimension (default that of center or max_radius, else random in "
            "1..10), a center and the maximum radii (a vector or one number)")
        // the bounds, the half-widths and the empty members, of the storage layout
        .def_property_readonly(
            "inf", [](const Interval &I) { return values(I.inf()); },
            "The lower bounds (..., n), (..., r, c) for an interval matrix")
        .def_property_readonly(
            "sup", [](const Interval &I) { return values(I.sup()); },
            "The upper bounds (..., n), (..., r, c) for an interval matrix")
        .def_property_readonly(
            "half_width", [](const Interval &I) { return values(I.half_width()); },
            "The half-widths (sup - inf) / 2 of the shape of the bounds (CORA's rad)")
        // the empty members as numpy booleans
        .def_property_readonly(
            "empty_mask",
            [](const Interval &I) { return empty_mask_array(I.empty_mask(), I.batch_shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def("is_empty", &Interval::is_empty, "Whether the interval is empty (every member)")
        .def(
            "linear_map",
            [](const Interval &I, const py::object &M) {
                return I.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M I enclosed by its interval hull")
        // the box of all points
        .def("plus", &Interval::plus, py::arg("I2"), "The sum with an interval, as a box")
        .def_static("unbounded", &Interval::unbounded, py::arg("n"),
                    "The box (-Inf, Inf)^n (CORA: interval.Inf)")
        .def("abs", &Interval::abs, "The image under the elementwise absolute value")
        .def("__abs__", &Interval::abs)
        .def("intersect", &Interval::intersect, py::arg("I2"),
             "The intersection; empty (empty_mask) if the boxes are disjoint")
        .def(
            "cart_prod",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.cart_prod(py::cast<Interval>(other));
                return I.cart_prod(point_of(other, "the point"));
            },
            py::arg("other"), "The Cartesian product with an interval or a point")
        .def_static("cat", &Interval::cat, py::arg("dim"), py::arg("intervals"),
                    "The intervals joined along dim (1: stacked, 2: side by side)")
        .def(
            "boundary_point",
            [](const Interval &I, const py::object &dir, const py::object &start) {
                std::optional<Tensor> from;
                // the start point defaults to the center
                if (!start.is_none()) from = point_of(start, "the start point");
                return values(I.boundary_point(point_of(dir, "dir"), from));
            },
            py::arg("dir"), py::arg("start") = py::none(),
            "The point where the ray from start (default: the center) along dir leaves the box")
        .def("acos", &Interval::acos, "The image under the arccosine")
        .def("asin", &Interval::asin, "The image under the arcsine")
        .def("atan", &Interval::atan, "The image under the arctangent")
        .def("acosh", &Interval::acosh, "The image under the inverse hyperbolic cosine")
        .def("asinh", &Interval::asinh, "The image under the inverse hyperbolic sine")
        .def("atanh", &Interval::atanh, "The image under the inverse hyperbolic tangent")
        .def("atan2", &Interval::atan2, py::arg("I2"),
             "The hull of atan2(y, x) at the four corners, y from this interval, x from I2")
        .def("cos", &Interval::cos, "The image under the cosine (CORA's case analysis)")
        .def("cosh", &Interval::cosh, "The image under the hyperbolic cosine")
        .def("exp", &Interval::exp, "The image under the exponential")
        .def("convex_hull", &Interval::convex_hull, py::arg("I2"),
             "The hull of two boxes; an empty one returns the other")
        // hull of the points
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Interval::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), "The smallest box around the points, the rows of (..., N, n)")
        .def_static("empty", &Interval::empty, py::arg("n"), "The empty interval of n dimensions")
        .def_static(
            "horzcat", [](const py::list &items) { return Interval::horzcat(intervals_of(items)); },
            py::arg("items"), "Intervals (or points, as arrays) joined side by side")
        .def_static(
            "vertcat", [](const py::list &items) { return Interval::vertcat(intervals_of(items)); },
            py::arg("items"), "Intervals (or points, as arrays) stacked")
        .def(
            "enlarge",
            [](const Interval &I, const py::object &factor) {
                if (is_number(factor)) return I.enlarge(py::cast<double>(factor));
                return I.enlarge(point_of(factor, "the factor"));
            },
            py::arg("factor"), "The box scaled about its center by a number or per dimension")
        // transposes
        .def("ctranspose", &Interval::ctranspose, "The transpose of an interval matrix")
        .def("transpose", &Interval::transpose, "The transpose of an interval matrix")
        .def_property_readonly("T", &Interval::transpose, "The transposed box")
        .def(
            "supremum", [](const Interval &I) { return values(I.supremum()); }, "The upper bound")
        .def(
            "split", [](const Interval &I, int64_t n) { return I.split(n); }, py::arg("n"),
            "The two halves of the box cut at the center of coordinate n (0-based)")
        .def("sum", &Interval::sum, py::arg("dim") = py::none(),
             "The sum of the entries along dim (1: down the rows, 2: along the columns)")
        .def("tril", &Interval::tril, py::arg("K") = 0,
             "The lower triangular part from the K-th diagonal on")
        .def("triu", &Interval::triu, py::arg("K") = 0,
             "The upper triangular part from the K-th diagonal on")
        .def(
            "volume", [](const Interval &I) { return values(I.volume()); },
            "The product of the widths of the box")
        .def("zonotope", &Interval::zonotope,
             "The zonotope with the center and the radius as generators")
        .def("sqrt", &Interval::sqrt, "The image under the square root")
        // tangent functions
        .def("tan", &Interval::tan,
             "The image under the tangent (the line where a pole may lie inside)")
        .def("tanh", &Interval::tanh, "The image under the hyperbolic tangent")
        .def(
            "times",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.times(py::cast<Interval>(other));
                return I.times(operand(I, other, "the factor"));
            },
            py::arg("other"), "The entrywise product with a box or with numbers (CORA's .*)")
        .def("diag", &Interval::diag, py::arg("k") = 0,
             "A vector as a diagonal matrix, a matrix as its k-th diagonal")
        .def("dirac", &Interval::dirac, py::arg("n") = 0,
             "The n-th derivative of the Dirac delta on the box")
        .def(
            "infimum", [](const Interval &I) { return values(I.infimum()); }, "The lower bound")
        // the interval matrix of a box
        .def("interval_matrix", &Interval::interval_matrix,
             "The interval matrix [c - r, c + r] of the center and the radius")
        // the predicates of a batch of boxes answer a bool array, one flag per box
        .def(
            "is_bounded", [](const Interval &I) { return values(I.is_bounded()); },
            "Whether no bound is infinite; a bool array of the batch shape for a batch")
        // predicates of the box
        .def(
            "is_full_dim", [](const Interval &I, Tol tol) { return values(I.is_full_dim(tol)); },
            py::arg("tol") = py::none(),
            "Whether the box has a nonempty interior; tol=None: the repository tolerance")
        // meeting and equality, too, answer a mask
        .def(
            "is_intersecting",
            [](const Interval &I, const py::object &other, const std::string &method, Tol tol) {
                if (py::isinstance<Interval>(other))
                    return values(I.is_intersecting(py::cast<Interval>(other), method, tol));
                return values(I.is_intersecting(point_of(other, "the point"), method, tol));
            },
            py::arg("other"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the box meets another box or contains a point, up to tol")
        .def(
            "isequal",
            [](const Interval &I, const py::object &other, Tol tol) {
                if (py::isinstance<Interval>(other))
                    return values(I.isequal(py::cast<Interval>(other), tol));
                return values(I.isequal(point_of(other, "the point"), tol));
            },
            py::arg("other"), py::arg("tol") = py::none(),
            "Whether the bounds agree up to tol; infinite bounds must be the same")
        // comparisons of boxes
        .def("less_equal", &Interval::less_equal, py::arg("I2"), "Whether the box lies in I2")
        .def("less", &Interval::less, py::arg("I2"), "Whether the box lies strictly in I2")
        .def(
            "minus",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.minus(py::cast<Interval>(other));
                return I.minus(operand(I, other, "the subtrahend"));
            },
            py::arg("other"), "The difference with a box, a number or a point")
        .def("divide", &Interval::divide, py::arg("d"),
             "The box divided by a number (CORA's mrdivide); d = 0 gives the whole line")
        .def(
            "kron",
            [](const Interval &I, const py::object &other, bool left) {
                if (py::isinstance<Interval>(other)) return I.kron(py::cast<Interval>(other));
                const Tensor A = matrix_of(other, "the factor");
                return left ? Interval::kron(A, I) : I.kron(A);
            },
            py::arg("other"), py::arg("left") = false,
            "The Kronecker product with a box or a matrix; left=True puts the matrix first")
        // matrix powers and maxima
        .def("matrix_power", &Interval::matrix_power, py::arg("exponent"),
             "The power of a square interval matrix")
        .def(
            "max",
            [](const Interval &I, const py::object &other) -> py::object {
                if (other.is_none()) return values(I.max());
                if (py::isinstance<ContSet>(other))
                    return py::cast(I.max(py::cast<const ContSet &>(other)));
                return py::cast(I.max(operand(I, other, "the operand")));
            },
            py::arg("other") = py::none(),
            "The elementwise larger of two boxes; without an argument the upper bound")
        .def(
            "min",
            [](const Interval &I, const py::object &other) -> py::object {
                if (other.is_none()) return values(I.min());
                if (py::isinstance<ContSet>(other))
                    return py::cast(I.min(py::cast<const ContSet &>(other)));
                // minima of two boxes
                return py::cast(I.min(operand(I, other, "the operand")));
            },
            py::arg("other") = py::none(),
            "The elementwise smaller of two boxes; without an argument the lower bound")
        .def(
            "mink_diff",
            [](const Interval &I, const py::object &S, const std::optional<std::string> &method) {
                if (py::isinstance<Interval>(S)) return I.mink_diff(py::cast<Interval>(S));
                if (py::isinstance<ContSet>(S))
                    return I.mink_diff(py::cast<const ContSet &>(S), method);
                return I.mink_diff(point_of(S, "the point"));
            },
            py::arg("S"), py::arg("method") = py::none(),
            "The box of x with x + S in the box; empty if there is none")
        .def(
            "unite",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.unite(py::cast<Interval>(other));
                // union with a box or a point
                return I.unite(point_of(other, "the point"));
            },
            py::arg("other"), "The smallest box around the box and a box or a point")
        .def_static("origin", &Interval::origin, py::arg("n"), "The box {0} of n dimensions")
        .def(
            "quad_map",
            [](const Interval &I, const py::list &Q) { return I.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "The box around (x' Q[i] x) for x in the box; Q[i] are (n, n) matrices")
        .def(
            "quad_map",
            [](const Interval &I, const Interval &I2, const py::list &Q) {
                return I.quad_map(I2, matrix_list_of(Q));
            },
            py::arg("I2"), py::arg("Q"), "The box around (x1' Q[i] x2) for x1 in the box, x2 in I2")
        .def("log", &Interval::log, "The image under the natural logarithm")
        .def("sin", &Interval::sin, "The image under the sine (CORA: cos(I - pi/2))")
        .def("sinh", &Interval::sinh, "The image under the hyperbolic sine")
        .def("sign", &Interval::sign, "The hull of the sign of the bounds")
        // signs and rounding
        .def(
            "round",
            [](const Interval &I, int64_t digits, const std::string &type) {
                return I.round(digits, type);
            },
            py::arg("digits") = 0, py::arg("type") = "decimals",
            "The bounds rounded to digits decimals, halves away from zero")
        .def(
            "ball_radius", [](const Interval &I) { return values(I.ball_radius()); },
            "The radius of the ball around the center that encloses the box (CORA's radius)")
        .def(
            "power",
            [](const Interval &I, const py::object &e) {
                if (py::isinstance<Interval>(e)) return I.power(py::cast<Interval>(e));
                if (is_number(e)) return I.power(py::cast<double>(e));
                return I.power(point_of(e, "the exponent"));
            },
            py::arg("exponent"),
            "The elementwise power: exponent a number, an array of the shape of the bounds or a "
            "box")
        // powers of a box
        .def_static(
            "power_of",
            [](const py::object &base, const Interval &exponent) {
                return Interval::power(operand(exponent, base, "the base"), exponent);
            },
            py::arg("base"), py::arg("exponent"), "Numbers to the power of a box")
        .def(
            "rdivide",
            [](const Interval &I, const py::object &other) {
                if (py::isinstance<Interval>(other)) return I.rdivide(py::cast<Interval>(other));
                return I.rdivide(operand(I, other, "the denominator"));
            },
            py::arg("denominator"), "The entrywise quotient with a box or numbers (CORA's ./)")
        .def_static(
            "rdivide_of",
            [](const py::object &numerator, const Interval &denominator) {
                return Interval::rdivide(operand(denominator, numerator, "the numerator"),
                                         denominator);
            },
            py::arg("numerator"), py::arg("denominator"), "Numbers over a box, entrywise")
        // products and partitions
        .def("prod", &Interval::prod, py::arg("dim") = py::none(),
             "The product of the rows (dim=1) or the columns (dim=2) of an interval matrix")
        .def("partition", &Interval::partition, py::arg("splits"),
             "The splits^n boxes of an equal grid cut of the box")
        .def("project_high_dim", &Interval::project_high_dim, py::arg("N"), py::arg("proj"),
             "The box in N dimensions at the coordinates proj (0-based), [0, 0] elsewhere")
        .def("reduce", &Interval::reduce, py::arg("order") = 1,
             "The box itself: an interval has no generators to reduce")
        .def("representsa", &Interval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the box is also a set of the CORA type, e.g. 'point', 'origin', 'zonotope'")
        // CORA's method first ('exact' or 'approx'), then without it
        .def(
            "contains",
            [](const Interval &I, const py::object &p, const std::string &method, Tol tol) {
                return values(I.contains(point_of(p, "the point"), method, tol));
            },
            py::arg("p"), py::arg("method"), py::arg("tol") = py::none(),
            "Whether p is in the box enlarged by tol; method is 'exact' or 'approx'")
        .def(
            "contains",
            [](const Interval &I, const py::object &p, Tol tol) {
                // a point (..., n) of a box, or a matrix (..., r, c) of an interval matrix
                return values(I.contains(point_of(p, "the point"), tol));
            },
            py::arg("p"), py::arg("tol") = py::none(),
            "Whether p (a point, or a matrix of an interval matrix) is in the box enlarged by tol; "
            "a bool array of the batch shape for a batch")
        // interval matrices: CORA's intervalMatrix is an Interval of matrix bounds
        .def_static(
            "from_center_delta",
            [](const py::object &center, const py::object &delta) {
                return Interval::from_center_delta(tensor_of(center, "center"),
                                                   tensor_of(delta, "delta"));
            },
            py::arg("center"), py::arg("delta"),
            "The interval matrix C +- |D| (CORA's intervalMatrix(C, D))")
        // a random interval matrix (CORA's intervalMatrix.generateRandom)
        .def_static(
            "generate_random_matrix",
            [](cora::Rng &rng, const std::optional<std::array<int64_t, 2>> &dimension,
               const py::object &center, const py::object &max_radius) {
                std::optional<Tensor> c, r;
                if (!center.is_none()) c = tensor_of(center, "center");
                // one number is the radius of every entry
                if (!max_radius.is_none())
                    r = is_number(max_radius)
                            ? Tensor::from_data({py::cast<double>(max_radius)}, {1, 1})
                            : tensor_of(max_radius, "max_radius");
                return Interval::generate_random_matrix(rng, dimension, c, r);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("max_radius") = py::none(),
            "A random interval matrix: the dimension (rows, cols), a center and the radii")
        // products, the exact square, the norm and the vertices of an interval matrix
        .def(
            "matmul",
            [](const Interval &A, const py::object &B) {
                if (py::isinstance<Interval>(B)) return A.matmul(py::cast<Interval>(B));
                return A.matmul(matrix_of(B, "the matrix"));
            },
            py::arg("B"), "[A] [B] or [A] M: the product of interval matrices (CORA's mtimes)")
        .def("exact_square", &Interval::exact_square, "The entrywise range of M @ M")
        .def(
            "infinity_norm", [](const Interval &A) { return values(A.infinity_norm()); },
            "The largest absolute row sum of abs(A)")
        // the vertices, as a list of matrices per batch member
        .def(
            "vertex_matrices",
            [](const Interval &A) {
                py::list matrices;
                for (const Tensor &V : A.vertex_matrices()) matrices.append(matrix(V));
                return matrices;
            },
            "The distinct vertex matrices of an interval matrix, one (K, rows, cols) array per "
            "batch member");
}

/// The series of mat_exp.expm as the object Python reads: the enclosure, the powers, their first
/// order and the remainder; and the two parts of expm_mixed.
void bind_expm_results(py::module_ &m) {
    using mat_exp::ExpmMixedResult;
    using mat_exp::ExpmResult;
    py::class_<ExpmResult>(m, "ExpmResult", "The result of mat_exp.expm")
        .def_readonly("enclosure", &ExpmResult::enclosure, "The enclosure of the series")
        .def_readonly("powers", &ExpmResult::powers,
                      "The powers of A that were multiplied, from first_order on")
        .def_readonly("first_order", &ExpmResult::first_order, "The order of powers[0]")
        .def_readonly("remainder", &ExpmResult::remainder, "The remainder box");
    py::class_<ExpmMixedResult>(m, "ExpmMixedResult", "The result of mat_exp.expm_mixed")
        .def_readonly("enclosure", &ExpmMixedResult::enclosure,
                      "The sum of the terms to the intermediate order")
        .def_readonly("enclosure_rest", &ExpmMixedResult::enclosure_rest, "The rest of the series")
        .def_readonly("powers", &ExpmMixedResult::powers,
                      "The powers of orders 1 to intermediate_order")
        .def_readonly("powers2", &ExpmMixedResult::powers2, "The powers of the second part")
        .def_readonly("remainder", &ExpmMixedResult::remainder, "The remainder box");
}

/// An optional initial order and power, given together or not at all.
bool initial_given(const std::optional<int64_t> &order, const std::optional<Interval> &power,
                   const char *what) {
    if (order.has_value() != power.has_value())
        CORA_FAIL(Error::wrong_value,
                  std::string(what) + ": give initial_order and initial_power together");
    return order.has_value();
}

/// The matrix exponential of an interval matrix: the submodule cora.mat_exp.
void bind_mat_exp(py::module_ &parent) {
    // the submodule and the types of its results
    py::module_ m = parent.def_submodule(
        "mat_exp", "The matrix exponential of an interval matrix (an Interval of matrix bounds)");
    bind_expm_results(m);
    using Opt = std::optional<int64_t>;
    using OptI = std::optional<Interval>;
    using IntervalPair = std::pair<Interval, Interval> (*)(const Interval &, double);
    m.def("dependent_terms", static_cast<IntervalPair>(&mat_exp::dependent_terms), py::arg("A"),
          py::arg("r"),
          "(r^2 A^2, I + A r + A^2 r^2 / 2): the exact square and the second-order terms");
    m.def("exponential_remainder", &mat_exp::exponential_remainder, py::arg("A"),
          py::arg("max_order"), "The remainder box of the Taylor series of the matrix exponential");
    // the powers and the series, each with an optional start
    m.def(
        "powers",
        [](const Interval &A, int64_t max_order, Opt initial_order, const OptI &initial_power) {
            if (initial_given(initial_order, initial_power, "powers"))
                return mat_exp::powers(A, max_order, *initial_order, *initial_power);
            return mat_exp::powers(A, max_order);
        },
        py::arg("A"), py::arg("max_order"), py::arg("initial_order") = py::none(),
        py::arg("initial_power") = py::none(),
        "The powers from order initial_order (default 1) to max_order, each times A from the "
        "right");
    // the enclosures of the exponential
    m.def(
        "expm",
        [](const Interval &A, int64_t max_order, std::optional<double> r, Opt initial_order,
           const OptI &initial_power) {
            if (initial_given(initial_order, initial_power, "expm"))
                return mat_exp::expm(A, r.value_or(1.0), max_order, *initial_order, *initial_power);
            return r ? mat_exp::expm(A, *r, max_order) : mat_exp::expm(A, max_order);
        },
        py::arg("A"), py::arg("max_order") = 10, py::arg("r") = py::none(),
        py::arg("initial_order") = py::none(), py::arg("initial_power") = py::none(),
        "The enclosure of exp(M) over the set: the series to max_order with the dependent terms");
    // every power on its own, without the dependent terms
    m.def(
        "expm_independent",
        [](const Interval &A, int64_t max_order, Opt initial_order, const OptI &initial_power) {
            if (initial_given(initial_order, initial_power, "expm_independent"))
                return mat_exp::expm_independent(A, max_order, *initial_order, *initial_power);
            return mat_exp::expm_independent(A, max_order);
        },
        py::arg("A"), py::arg("max_order"), py::arg("initial_order") = py::none(),
        py::arg("initial_power") = py::none(),
        "The enclosure of exp(M) with every power evaluated independently");
    using Mixed = mat_exp::ExpmMixedResult (*)(const Interval &, double, int64_t, int64_t);
    m.def("expm_mixed", static_cast<Mixed>(&mat_exp::expm_mixed), py::arg("A"), py::arg("r"),
          py::arg("intermediate_order"), py::arg("max_order"),
          "The series in two parts, up to and beyond intermediate_order");
    using IndMixed = mat_exp::ExpmMixedResult (*)(const Interval &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<IndMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          "The independent-power series in two parts, up to and beyond intermediate_order");
    // CORA's other algorithms and bounds
    m.def("expm_taylor_horner_scaling", &mat_exp::expm_taylor_horner_scaling, py::arg("A"),
          py::arg("max_order"), py::arg("style"), py::arg("scaling_exponent") = 1,
          "The exponential by the Taylor series (style 0), Horner (1) or scaling and squaring (2); "
          "None where the series does not converge");
    m.def("expm_different_algorithms", &mat_exp::expm_different_algorithms, py::arg("A"),
          py::arg("max_order"), py::arg("style"), py::arg("scaling_exponent") = 1,
          "As expm_taylor_horner_scaling, and style 4: expm at the step 1");
    m.def(
        "expm_norm_infinity",
        [](const Interval &A, double t) { return values(mat_exp::expm_norm_infinity(A, t)); },
        py::arg("A"), py::arg("t"), "CORA's closed-form bound of the exponential's remainder norm");
    m.def(
        "expm_absolute_bound",
        [](const Interval &A, double t) { return matrix(mat_exp::expm_absolute_bound(A, t)); },
        py::arg("A"), py::arg("t"), "CORA's matrix bound of the absolute value of the exponential");
}

/// The matrix exponential of a matrix zonotope (Zonotope.matrix): overloads in cora.mat_exp.
void bind_mat_zonotope(py::module_ &parent) {
    py::module_ m = parent.attr("mat_exp").cast<py::module_>();
    using mat_exp::ExpmOneParamResult;
    using mat_exp::ZonotopeExpmMixedResult;
    // the result of the two-part series
    py::class_<ZonotopeExpmMixedResult>(m, "ZonotopeExpmMixedResult",
                                        "The result of mat_exp.expm_mixed of a matrix zonotope")
        .def_readonly("enclosure", &ZonotopeExpmMixedResult::enclosure,
                      "The terms to the intermediate order, a matrix zonotope")
        .def_readonly("enclosure_rest", &ZonotopeExpmMixedResult::enclosure_rest,
                      "The rest of the series, an interval matrix")
        .def_readonly("powers", &ZonotopeExpmMixedResult::powers,
                      "The powers of orders 1 to intermediate_order")
        .def_readonly("powers2", &ZonotopeExpmMixedResult::powers2, "The powers of the second part")
        .def_readonly("remainder", &ZonotopeExpmMixedResult::remainder, "The remainder box");
    // the result of the one-parameter exponential
    py::class_<ExpmOneParamResult>(m, "ExpmOneParamResult", "The result of mat_exp.expm_one_param")
        .def_readonly("enclosure", &ExpmOneParamResult::enclosure,
                      "The matrix zonotope of the Taylor terms")
        .def_readonly("remainder", &ExpmOneParamResult::remainder, "The remainder box, to be added")
        .def_readonly("powers", &ExpmOneParamResult::powers,
                      "The powers of r M, powers[k] of order k + 1")
        .def_readonly("constant_input", &ExpmOneParamResult::constant_input,
                      "With an input, the zonotope of its terms, else None");
    // the series of a matrix zonotope
    using ZonotopePair = std::pair<Zonotope, Zonotope> (*)(const Zonotope &, double);
    m.def("dependent_terms", static_cast<ZonotopePair>(&mat_exp::dependent_terms), py::arg("A"),
          py::arg("r"), "(r^2 A^2, I + A r + A^2 r^2 / 2) of a matrix zonotope");
    m.def("matrix_power", &mat_exp::matrix_power, py::arg("A"), py::arg("exponent"),
          "The power A^k of a square matrix zonotope (the identity for 0)");
    m.def(
        "powers",
        [](const Zonotope &A, int64_t max_order, std::optional<int64_t> initial_order,
           const std::optional<Zonotope> &initial_power) {
            if (initial_order.has_value() != initial_power.has_value())
                CORA_FAIL(Error::wrong_value,
                          "powers: give initial_order and initial_power together");
            if (initial_order) return mat_exp::powers(A, max_order, *initial_order, *initial_power);
            return mat_exp::powers(A, max_order);
        },
        py::arg("A"), py::arg("max_order"), py::arg("initial_order") = py::none(),
        py::arg("initial_power") = py::none(),
        "The powers of a matrix zonotope from initial_order (default 1) to max_order");
    // the enclosures of the exponential
    m.def("expm", py::overload_cast<const Zonotope &, int64_t>(&mat_exp::expm), py::arg("A"),
          py::arg("max_order") = 10, "The enclosure of exp(M) over a matrix zonotope");
    m.def("expm_independent",
          py::overload_cast<const Zonotope &, int64_t>(&mat_exp::expm_independent), py::arg("A"),
          py::arg("max_order"), "The enclosure of exp(M) with every power on its own");
    using Mixed = ZonotopeExpmMixedResult (*)(const Zonotope &, double, int64_t, int64_t);
    m.def("expm_mixed", static_cast<Mixed>(&mat_exp::expm_mixed), py::arg("A"), py::arg("r"),
          py::arg("intermediate_order"), py::arg("max_order"),
          "The series of a matrix zonotope in two parts, up to and beyond intermediate_order");
    using IndMixed = ZonotopeExpmMixedResult (*)(const Zonotope &, int64_t, int64_t);
    m.def("expm_independent_mixed", static_cast<IndMixed>(&mat_exp::expm_independent_mixed),
          py::arg("A"), py::arg("intermediate_order"), py::arg("max_order"),
          "The independent-power series of a matrix zonotope in two parts");
    m.def(
        "expm_one_param",
        [](const Zonotope &A, double r, int64_t max_order, const py::object &u_trans) {
            if (u_trans.is_none()) return mat_exp::expm_one_param(A, r, max_order);
            if (py::isinstance<Zonotope>(u_trans))
                return mat_exp::expm_one_param(A, r, max_order, py::cast<Zonotope>(u_trans));
            const Tensor u = point_of(u_trans, "u_trans"); // the zonotope (u, 0)
            return mat_exp::expm_one_param(A, r, max_order,
                                           Zonotope(u, u.zeros_like({0, u.shape().back()})));
        },
        py::arg("A"), py::arg("r"), py::arg("max_order"), py::arg("u_trans") = py::none(),
        "The Taylor series of exp(M r) for the matrices C + b G of a set with one generator, "
        "with the terms of an input u_trans (a zonotope with one generator or a vector)");
}

/// The set without points: what Python adds to the inherited ContSet methods.
void bind_empty_set(py::module_ &m) {
    py::class_<EmptySet, ContSet>(m, "EmptySet", "The empty set of n dimensions.")
        .def(py::init([](const std::optional<int64_t> &n) {
                 if (!n)
                     CORA_FAIL(Error::no_input_in_set_constructor,
                               "EmptySet: give the dimension, e.g. EmptySet(2)");
                 return EmptySet(*n);
             }),
             py::arg("n") = py::none(), "The empty set of n >= 0 dimensions")
        .def_static("empty", &EmptySet::empty, py::arg("n"), "The empty set of n dimensions")
        .def("is_bounded", &EmptySet::is_bounded, "Whether the set is bounded: always")
        .def("intersect", &EmptySet::intersect, py::arg("S"), "The intersection with S: empty")
        .def(
            "plus",
            [](const EmptySet &E, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return E.plus(py::cast<const ContSet &>(S));
                // the sum with a set or with a vector is empty
                return E.plus(point_of(S, "the vector"));
            },
            py::arg("S"), "The sum with a set or a vector: empty")
        .def(
            "convex_hull",
            [](const EmptySet &E, const py::object &S) {
                return object_of(E.convex_hull(set_of(S)));
            },
            py::arg("S"), "The convex hull with S: S itself")
        .def(
            // the next step of the same case
            "contains",
            [](const EmptySet &E, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<ContSet>(S))
                    return E.contains(py::cast<const ContSet &>(S), method, tol);
                return E.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether S (a set, or points (N, n)) is contained: only if it is empty")
        .def(
            "is_intersecting",
            [](const EmptySet &E, const py::object &S, const std::string &method, Tol tol) {
                return E.is_intersecting(set_of(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether S meets the set: never")
        // the set is empty and the sum equals the other
        .def("isequal", &EmptySet::isequal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether S is the empty set of the same dimension")
        .def(
            "linear_map",
            [](const EmptySet &E, const py::object &M) {
                if (is_number(M)) return E.linear_map(py::cast<double>(M));
                if (py::isinstance<Interval>(M)) return E.linear_map(py::cast<Interval>(M));
                return E.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "The image under a matrix, an interval matrix or a number: empty")
        .def("project_high_dim", &EmptySet::project_high_dim, py::arg("N"), py::arg("proj"),
             "The empty set in N dimensions, with the checks of lift")
        .def_static("generate_random", &EmptySet::generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(),
                    "The empty set of the dimension, or of a random one in 1..10")
        .def("ball_radius", &EmptySet::ball_radius, "The radius of the smallest ball around it: 0")
        .def("volume", &EmptySet::volume, "The volume: 0")
        .def("complement", &EmptySet::complement, "The complement: the whole space")
        // set predicates of the empty set
        .def(
            "representsa", &EmptySet::representsa, py::arg("type"), py::arg("tol") = py::none(),
            "Whether the set is also a set of CORA's type: true for all that have an empty member");
}

/// The matrices of a cubic map T[i][k] from Python: a list of rows, each a list of arrays.
std::vector<std::vector<Tensor>> matrices_of(const py::list &T) {
    std::vector<std::vector<Tensor>> out;
    for (const py::handle &row : T) {
        out.emplace_back();
        for (const py::handle &M : py::reinterpret_borrow<py::sequence>(row))
            out.back().push_back(tensor_of(M, "a matrix of T"));
    }
    return out;
}

using Indices = std::vector<std::vector<int64_t>>;

// the next step of the same case
void bind_zonotope(py::module_ &m) {
    py::class_<Zonotope, ContSet>(m, "Zonotope", "The zonotope {c + G b : |b|_inf <= 1}.")
        .def(py::init<const Interval &>(), py::arg("I"), "A box as a zonotope")
        .def(py::init<const Capsule &>(), py::arg("C"), "A zonotope that holds a capsule")
        .def(py::init<const ConZonotope &, const std::string &>(), py::arg("cz"),
             py::arg("method") = "nullSpace", "A zonotope that holds a constrained zonotope")
        .def(py::init<const Ellipsoid &, const std::string &>(), py::arg("E"),
             py::arg("method") = "outer:box", "A zonotope that holds or lies in an ellipsoid")
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", "A zonotope that holds a polytope")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "The member of least volume")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "A zonotope that holds the set")
        .def(py::init([](const Array &c, const Array &G) {
                 return Zonotope(point_of(c, "the center"), tensor_of(G, "the generators"));
             }),
             py::arg("center"), py::arg("generators"),
             "center (..., n) and generators (..., m, n), one generator per row")
        // the list filter and the conversions of a zonotope
        .def_static("filter_out", &Zonotope::filter_out, py::arg("zonotopes"),
                    "The indices (0-based) of the zonotopes that no other zonotope contains")
        // the simplex around it, and the matrix zonotope of its columns
        .def("simplex", &Zonotope::simplex, "A simplex (as a Polytope) that contains the zonotope")
        .def("polytope", &Zonotope::polytope, "The same set in halfspace form")
        .def("mat_zonotope", &Zonotope::mat_zonotope,
             "The same set as a matrix zonotope of n x 1 matrices")
        // matrix zonotopes: sets of matrices
        .def_static(
            "matrix",
            [](const Array &C, const Array &G) {
                return Zonotope::matrix(tensor_of(C, "the center"), tensor_of(G, "the generators"));
            },
            py::arg("center"), py::arg("generators"),
            "A matrix zonotope: the center C (..., rows, cols), the generators G (..., h, rows, "
            "cols)")
        .def_static("from_interval_matrix", &Zonotope::from_interval_matrix, py::arg("A"),
                    "An interval matrix as a matrix zonotope: one generator per entry")
        // the kind of its elements, the stacked matrices, the transpose and the corners
        .def_property_readonly("elem_rank", &Zonotope::elem_rank,
                               "1 for a set of vectors, 2 for a set of matrices")
        .def_property_readonly(
            "batch_shape",
            [](const Zonotope &Z) {
                const Shape shape = Z.batch_shape();
                return std::vector<int64_t>(shape.begin(), shape.end());
            },
            "The shape of the batch of sets, () for one set")
        .def_property_readonly(
            "elem_shape",
            [](const Zonotope &Z) {
                const Shape shape = Z.elem_shape();
                return std::vector<int64_t>(shape.begin(), shape.end());
            },
            "The shape of one element: (n) for vectors, (rows, cols) for matrices")
        .def_property_readonly("nr_generators", &Zonotope::nr_generators,
                               "The number of generators")
        .def(
            // the next step of the same case
            "corners", [](const Zonotope &Z) { return values(Z.corners()); },
            "The corners c + G s for every sign vector s in {-1, 1}^m, as rows (..., 2^m, n)")
        .def("stacked", &Zonotope::stacked,
             "The zonotope of the stacked matrices of a matrix zonotope, column by column")
        .def("transpose", &Zonotope::transpose, "The transposed matrices of a matrix zonotope")
        .def(
            "vertex_matrices",
            [](const Zonotope &A) {
                py::list matrices;
                for (const Tensor &V : A.vertex_matrices()) matrices.append(matrix(V));
                return matrices;
            },
            "The corner matrices of a matrix zonotope, one (K, rows, cols) array per batch member")
        // batches and random zonotopes
        .def_static("stack", &Zonotope::stack, py::arg("zonotopes"),
                    "A batch of zonotopes as one; fewer generators are padded with zeros")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const std::optional<int64_t> &nr_generators, const std::string &distribution) {
                return Zonotope::generate_random(rng, dimension, optional_point(center, "center"),
                                                 nr_generators, distribution);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("nr_generators") = py::none(), py::arg("distribution") = "uniform",
            "A random zonotope: the dimension (default that of center, else random in 1..10), a "
            "center, the number of generators (default 2 * dimension) and the distribution of "
            "their lengths ('uniform', 'exp' or 'gamma')")
        // the center and the generators of the zonotope
        .def_property_readonly(
            "center", [](const Zonotope &Z) { return matrix(Z.center()); },
            "The center c (..., n), of a matrix zonotope C (..., rows, cols)")
        .def_property_readonly(
            "generators", [](const Zonotope &Z) { return matrix(Z.generators()); },
            "The generators (..., m, n), one per row; of a matrix zonotope (..., h, rows, cols)")
        // points and maps
        .def(
            "rand_point",
            [](const Zonotope &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (..., N, n); type 'standard' or 'extreme'")
        .def(
            "linear_map",
            [](const Zonotope &Z, const py::object &M) {
                if (py::isinstance<Interval>(M)) return Z.linear_map(py::cast<Interval>(M));
                return Z.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M Z for a matrix (..., k, n), or an interval matrix")
        .def("plus", py::overload_cast<const Zonotope &>(&Zonotope::plus, py::const_),
             py::arg("Z2"), "The Minkowski sum with a zonotope or a box")
        // sums with other sets
        .def("plus", py::overload_cast<const Interval &>(&Zonotope::plus, py::const_), py::arg("I"),
             "The Minkowski sum with a zonotope or a box")
        .def("linear_combination", &Zonotope::linear_combination, py::arg("Z2"),
             "The zonotope of the convex combinations of this one and Z2")
        .def("reduce", &Zonotope::reduce, py::arg("order") = 1,
             "At most order * n generators; the smallest are enclosed by a box (Girard)")
        // the reduction by the share of the box
        .def("reduce_adaptive", &Zonotope::reduce_adaptive, py::arg("diag_percent"),
             "The generators of least Girard metric within diag_percent of the box's norm are "
             "enclosed by a box (CORA's reduce(Z, 'adaptive', diag_percent))")
        .def("reduce_pca", &Zonotope::reduce_pca,
             "The box of the generators in their principal axes (CORA's reduce(Z, 'pca', 1))")
        .def("abs", &Zonotope::abs, "|c| and |G| entrywise (not the image of the set)")
        .def("box", &Zonotope::box, "The box around the zonotope, as a zonotope")
        .def("compact", &Zonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(),
             "Without zero generators ('zeros'); 'all' also merges aligned ones; 'aligned': as is")
        .def(
            "cart_prod",
            [](const Zonotope &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.cart_prod(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.cart_prod(py::cast<Interval>(S));
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), "The Cartesian product with a zonotope, a box or a point")
        // enclose with a set
        .def(
            "enclose",
            [](const Zonotope &Z, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(Z).enclose(S2));
            },
            py::arg("S2"), "A zonotope that encloses both")
        .def(
            "enclose",
            [](const Zonotope &Z, const py::object &M, const Zonotope &Zplus) {
                return Z.enclose(tensor_of(M, "the matrix"), Zplus);
            },
            py::arg("M"), py::arg("Zplus"), "A zonotope that encloses Z and M Z + Zplus")
        .def(
            "convex_hull",
            [](const Zonotope &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.convex_hull(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.convex_hull(py::cast<Interval>(S));
                return Z.convex_hull(point_of(S, "the point"));
            },
            py::arg("S"), "A zonotope that encloses the convex hull with a zonotope, box or point")
        // intersect with a box or a zonotope
        .def(
            "intersect",
            [](const Zonotope &Z, const py::object &S, const std::string &method) {
                if (py::isinstance<Interval>(S)) return Z.intersect(py::cast<Interval>(S), method);
                return Z.intersect(py::cast<Zonotope>(S), method);
            },
            py::arg("S"), py::arg("method") = "conZonotope",
            "A zonotope that encloses the intersection: boxes exactly, else method 'averaging'")
        .def(
            "constraints_satisfied",
            [](const Zonotope &Z, const py::object &C, const py::object &d) {
                return Z.constraints_satisfied(tensor_of(C, "C"), point_of(d, "d"));
            },
            py::arg("C"), py::arg("d"), "True if C x < d is certain for the whole zonotope")
        .def(
            "cubic_map",
            [](const Zonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
                // the cubic map
                return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k of output i")
        .def(
            "cubic_map",
            [](const Zonotope &Z, const Zonotope &Z2, const Zonotope &Z3, const py::list &T,
               const std::optional<Indices> &ind) {
                return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("Z2"), py::arg("Z3"), py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of (x1' T[i] x2) x3 for x1 in Z, x2 in Z2, x3 in Z3")
        .def(
            "hausdorff_distance_to_box",
            [](const Zonotope &Z, const std::optional<std::string> &method) {
                return values(Z.hausdorff_distance_to_box(method));
            },
            py::arg("method") = py::none(),
            "A bound on the Hausdorff distance to the box: 'exact' (n <= 3), 'naive', 'wgreedy', "
            "'wopt'")
        // dominant directions
        .def(
            "dominant_directions",
            [](const Zonotope &Z, const std::optional<int> &filter_length1,
               const std::optional<int> &filter_length2) {
                return matrix(Z.dominant_directions(filter_length1, filter_length2));
            },
            py::arg("filter_length1") = py::none(), py::arg("filter_length2") = py::none(),
            "n generators (columns) that span a tight parallelotope around the zonotope")
        .def(
            "tensor_multiplication",
            [](const Zonotope &Z, const py::object &M, const Indices &perm, const Indices &comb,
               const std::vector<int64_t> &map) {
                return Z.tensor_multiplication(tensor_of(M, "M"), {perm, comb, map});
            },
            py::arg("M"), py::arg("perm"), py::arg("comb"), py::arg("map"),
            "(0, H) enclosing {sum_jkl M[i, j, k, l] x_j x_k x_l} for a zonotope centered at 0; "
            "perm (ordered generator triples), comb (its row count: the generators of H) and map")
        // tensor multiplication
        .def(
            "tensor_multiplication_zono",
            [](const Zonotope &Z, const py::object &M_center, const py::list &M_generators,
               const Indices &perm, const Indices &comb, const std::vector<int64_t> &map) {
                std::vector<Tensor> generators;
                for (const py::handle &M : M_generators)
                    generators.push_back(tensor_of(M, "a generator of M"));
                return Z.tensor_multiplication_zono(tensor_of(M_center, "M_center"), generators,
                                                    {perm, comb, map});
            },
            py::arg("M_center"), py::arg("M_generators"), py::arg("perm"), py::arg("comb"),
            py::arg("map"), "tensor_multiplication for a tensor zonotope: the sum over its parts")
        .def(
            "underapproximate",
            [](const Zonotope &Z, const py::object &S) {
                return matrix(S.is_none() ? Z.underapproximate()
                                          : Z.underapproximate(tensor_of(S, "S")));
            },
            py::arg("S") = py::none(),
            "Vertices c +- sum_j sign(s_i' g_j) g_j, rows (2k, n) for the directions S (k, n)")
        // the volume
        .def(
            "volume",
            [](const Zonotope &Z, const std::string &method, int order) {
                return values(Z.volume(method, order));
            },
            py::arg("method") = "exact", py::arg("order") = 5,
            "The volume: 'exact' (sum over the n-subsets of generators) or 'alamo' (a lower bound)")
        .def(
            "zonotope_norm",
            [](const Zonotope &Z, const py::object &p) {
                return values(Z.zonotope_norm(point_of(p, "p")));
            },
            py::arg("p"), "The norm of p with the zonotope centered at 0 as unit ball")
        .def(
            "zonotope_norm_minimizer",
            [](const Zonotope &Z, const py::object &p) {
                const auto [value, beta] = Z.zonotope_norm_minimizer(point_of(p, "p"));
                return py::make_tuple(values(value), values(beta));
            },
            py::arg("p"), "(norm, beta): the norm of p and the coefficients that reach it")
        // containment and norm minimizers
        .def(
            "contains",
            [](const Zonotope &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
                if (py::isinstance<Interval>(S))
                    return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
                return values(Z.contains(point_of(S, "the points"), method, tol));
            },
            // the next step of the same case
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the zonotope contains the points (..., n), a zonotope or a box; a bool array "
            "of the "
            "points' shape for points")
        // the point where a ray leaves the zonotope
        .def(
            "boundary_point",
            [](const Zonotope &Z, const py::object &dir, const std::optional<py::object> &start) {
                return values(
                    start ? Z.boundary_point(point_of(dir, "dir"), point_of(*start, "start"))
                          : Z.boundary_point(point_of(dir, "dir")));
            },
            py::arg("dir"), py::arg("start") = py::none(),
            "Where the ray from start (default: the center) in direction dir leaves the zonotope")
        // exact sums
        .def(
            "exact_plus",
            [](const Zonotope &Z, const Zonotope &Z2, const std::optional<int64_t> &k) {
                return Z.exact_plus(Z2, k);
            },
            py::arg("Z2"), py::arg("k") = py::none(),
            "The sum with the first min(m, m2, k) generators added pairwise (a subset of the plus)")
        .def(
            "generator_length",
            [](const Zonotope &Z) { return matrix(Z.generator_length().squeeze(-2)); },
            "The Euclidean length of every generator, (..., m)")
        .def("is_bounded", &Zonotope::is_bounded, "Always true")
        .def("is_full_dim", &Zonotope::is_full_dim, py::arg("tol") = py::none(),
             "Whether the generators span the space (singular values up to tol count as zero)")
        .def(
            "is_full_dim_subspace",
            [](const Zonotope &Z, Tol tol) {
                const auto [res, subspace] = Z.is_full_dim_subspace(tol);
                // the full-dimensional subspace
                return py::make_tuple(res, matrix(subspace));
            },
            py::arg("tol") = py::none(),
            "(res, subspace): is_full_dim and a basis (n, r) of the span")
        // equality with a zonotope, a box or a point
        .def(
            "isequal",
            [](const Zonotope &Z, const py::object &S, Tol tol) {
                if (py::isinstance<Zonotope>(S)) return Z.isequal(py::cast<Zonotope>(S), tol);
                if (py::isinstance<Interval>(S)) return Z.isequal(py::cast<Interval>(S), tol);
                return Z.isequal(point_of(S, "the point"), tol);
                // the next step of the same case
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether S (a zonotope, a box or a point) is the same set, up to tol")
        .def(
            "is_intersecting",
            [](const Zonotope &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(Z.is_intersecting(py::cast<Zonotope>(S), method, tol));
                if (py::isinstance<Interval>(S))
                    return py::bool_(Z.is_intersecting(py::cast<Interval>(S), method, tol));
                // intersection with sets or points
                return values(Z.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether Z and a zonotope, a box or points intersect; 'exact' (default) or 'approx'")
        .def(
            "minnorm",
            [](const Zonotope &Z) {
                const auto [value, x] = Z.minnorm();
                return py::make_tuple(values(value), values(x));
            },
            "(val, x): the distance from the center to the boundary and the nearest boundary point")
        .def(
            "intersect_strip",
            [](const Zonotope &Z, const py::object &C, const py::object &phi, const py::object &y,
               const py::object &method) {
                const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"),
                             yt = point_of(y, "y");
                if (py::isinstance<py::str>(method))
                    return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
                if (py::isinstance<py::dict>(method)) {
                    // the options of a dict
                    const py::dict d = py::cast<py::dict>(method);
                    const auto field = [&](const char *key) {
                        if (!d.contains(key))
                            CORA_FAIL(Error::wrong_field_value,
                                      std::string("intersect_strip: the observer needs the key '") +
                                          key + "'");
                        return tensor_of(d[key], key);
                    };
                    return Z.intersect_strip(Ct, pt, yt,
                                             {field("E"), field("F"), field("A"), field("C")});
                }
                return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("method") = "normGen",
            "Encloses the intersection with |C x - y| <= phi; method: a name, a gain (n, k) or "
            "a dict with the observer matrices E, F, A, C ('wang-FRad')")
        .def_static(
            "enclose_points",
            [](const py::object &points, const py::object &method) {
                // enclose points with a method
                if (py::isinstance<py::str>(method))
                    return Zonotope::enclose_points(point_of(points, "the points"),
                                                    py::cast<std::string>(method));
                return Zonotope::enclose_points(point_of(points, "the points"),
                                                tensor_of(method, "the frame U"));
            },
            py::arg("points"), py::arg("method") = "maiga",
            "A zonotope containing the points (N, n): 'maiga', 'stursberg', or the frame U (n, n)")
        .def_static(
            "enclose_many",
            [](const std::vector<Zonotope> &Zs, const py::object &direction) {
                const auto [Z, inverse] =
                    Zonotope::enclose_many(Zs, point_of(direction, "direction"));
                return py::make_tuple(Z, matrix(inverse));
            },
            py::arg("zonotopes"), py::arg("direction"),
            "(Z, rot_inv): a box oriented along the direction around the zonotopes, and the "
            "inverse of its frame")
        // Minkowski difference
        .def(
            "mink_diff",
            [](const Zonotope &Z, const py::object &S2, const std::optional<std::string> &method) {
                // no method: CORA's default "approx"
                const std::string mode = method.value_or("approx");
                if (py::isinstance<Zonotope>(S2)) return Z.mink_diff(py::cast<Zonotope>(S2), mode);
                if (py::isinstance<Interval>(S2)) return Z.mink_diff(py::cast<Interval>(S2), mode);
                return Z.mink_diff(point_of(S2, "the point"), mode);
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference with a zonotope, a box or a point; methods: approx, inner, "
            "exact, outer, outer:coarse")
        .def_static("origin", &Zonotope::origin, py::arg("n"), "The zonotope {0} of n dimensions")
        .def(
            "ball_radius", [](const Zonotope &Z) { return values(Z.ball_radius()); },
            "A bound on the distance from the center: the norm of the radius of the box")
        .def("rank", &Zonotope::rank, py::arg("tol") = py::none(),
             "The rank of the generators; singular values up to tol count as zero")
        .def("representsa", &Zonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the zonotope is also a set of the CORA type ('origin', 'point', 'interval', "
             "'parallelotope', 'capsule', 'zonotope', ...)")
        // projection and rotation
        .def("project_high_dim", &Zonotope::project_high_dim, py::arg("N"), py::arg("dims"),
             "In N dimensions, with state i at position dims[i] and zeros elsewhere")
        .def("rotate", &Zonotope::rotate, py::arg("dims"), py::arg("angle"),
             "Turned by angle (radians) in the plane of the two states dims")
        .def(
            "quad_map",
            [](const Zonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "An enclosure of (x' Q[i] x) for x in Z; Q[i] are (n, n) matrices")
        .def(
            "quad_map",
            [](const Zonotope &Z, const Zonotope &Z2, const py::list &Q) {
                return Z.quad_map(Z2, matrix_list_of(Q));
            },
            py::arg("Z2"), py::arg("Q"), "An enclosure of (x1' Q[i] x2) for x1 in Z, x2 in Z2")
        .def("split", py::overload_cast<>(&Zonotope::split, py::const_),
             "One pair of halves of the box around Z per coordinate")
        .def("split", py::overload_cast<int64_t>(&Zonotope::split, py::const_), py::arg("N"),
             "The halves of the box around Z cut at the center of coordinate N")
        .def("split", py::overload_cast<int64_t, int>(&Zonotope::split, py::const_), py::arg("N"),
             py::arg("max_order"), "The halves along generator N of Z reduced to max_order")
        // splitting
        .def(
            "split",
            [](const Zonotope &Z, const py::object &dir) { return Z.split(point_of(dir, "dir")); },
            py::arg("dir"), "The halves cut by a plane through the center normal to dir")
        // the number overload first: an object parameter would take it as aux_dir
        .def(
            "split",
            [](const Zonotope &Z, const py::object &a, double d) {
                return Z.split(point_of(a, "a"), d);
            },
            py::arg("a"), py::arg("d"),
            "The pieces on the two sides of the plane a'x = d, or Z alone if the plane misses it")
        .def(
            "split",
            [](const Zonotope &Z, const py::object &orig_dir, const py::object &aux_dir) {
                // split along a direction
                return Z.split(point_of(orig_dir, "orig_dir"), point_of(aux_dir, "aux_dir"));
            },
            py::arg("orig_dir"), py::arg("aux_dir"),
            "The halves cut normal to aux_dir without its part along orig_dir")
        .def("split_first_gen", &Zonotope::split_first_gen,
             "The halves along the generator of the largest sum |g_j' g_k|")
        .def("split_longest_gen", &Zonotope::split_longest_gen,
             "The halves along the longest generator, c + g/2 first")
        .def("reduce_under_approx", &Zonotope::reduce_under_approx, py::arg("method"),
             py::arg("order"),
             "A zonotope inside Z with at most order * n generators: 'yang', 'raghuraman', "
             "'kochdumper'")
        .def(
            "unite",
            [](const Zonotope &Z, const py::object &S, const std::string &method,
               const std::optional<int> &order) {
                if (py::isinstance<Zonotope>(S))
                    return Z.unite(py::cast<Zonotope>(S), method, order);
                if (py::isinstance<Interval>(S))
                    return Z.unite(py::cast<Interval>(S), method, order);
                // a list of zonotopes is a union
                if (py::isinstance<py::list>(S) || py::isinstance<py::tuple>(S))
                    return Z.unite(py::cast<std::vector<Zonotope>>(S), method, order);
                return Z.unite(point_of(S, "the point"), method, order);
            },
            py::arg("S"), py::arg("method") = "linprog", py::arg("order") = py::none(),
            "A zonotope that contains the union with S (a zonotope, a box, a point or a list of "
            "zonotopes); methods linprog, iterative, parallelotope");
}

/// The operators with numbers and arrays, as CORA writes them: s * S, M * S and M @ S (the linear
/// map), S + v, S - v, -S. What an operator does not understand it hands back to Python
/// (NotImplemented), which raises the TypeError.
// ConZonotope -------------------------------------------------------------------------------------

/// A constrained zonotope from Python: a ConZonotope, or a zonotope or a box as one.
ConZonotope con_zonotope_of(const py::handle &o) {
    if (py::isinstance<ConZonotope>(o)) return py::cast<ConZonotope>(o);
    if (py::isinstance<Zonotope>(o)) return ConZonotope(py::cast<Zonotope>(o));
    if (py::isinstance<Interval>(o)) return ConZonotope(py::cast<Interval>(o));
    CORA_FAIL(Error::wrong_value, "cora: expected a ConZonotope, a Zonotope or an Interval");
}

void bind_con_zonotope(py::module_ &m) {
    py::class_<ConZonotope, ContSet>(m, "ConZonotope",
                                     "The constrained zonotope {c + G x : |x|_inf <= 1, A x = b}.")
        .def(
            py::init([](const py::object &c, const py::object &G, const py::object &A,
                        const py::object &b) {
                // constraints are given together or not at all
                if (A.is_none() != b.is_none())
                    CORA_FAIL(Error::wrong_input_in_constructor,
                              "ConZonotope: give the constraint matrix and the offset together");
                if (A.is_none()) return ConZonotope(point_of(c, "the center"), tensor_of(G, "G"));
                // the set with its constraints
                return ConZonotope(point_of(c, "the center"), tensor_of(G, "G"), tensor_of(A, "A"),
                                   point_of(b, "b"));
            }),
            py::arg("c"), py::arg("G"), py::arg("A") = py::none(), py::arg("b") = py::none(),
            "center c (..., n), generators G (..., m, n), one per row, and the constraints A x = b")
        // the conversions of the other sets
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A zonotope as a constrained zonotope")
        .def(py::init<const Polytope &, const std::string &, const std::optional<Interval> &>(),
             py::arg("P"), py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
             "The constrained zonotope of a polytope")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "The constrained zonotope of a bundle")
        .def(py::init<const Interval &>(), py::arg("I"), "A box as a constrained zonotope")
        .def_static(
            "from_matrix",
            [](const py::object &Z, const py::object &A, const py::object &b) {
                if (A.is_none() != b.is_none())
                    CORA_FAIL(Error::wrong_input_in_constructor,
                              "ConZonotope: give the constraint matrix and the offset together");
                return ConZonotope::from_matrix(
                    tensor_of(Z, "Z"),
                    A.is_none() ? std::nullopt : std::optional<Tensor>(tensor_of(A, "A")),
                    b.is_none() ? std::nullopt : std::optional<Tensor>(point_of(b, "b")));
            },
            py::arg("Z"), py::arg("A") = py::none(), py::arg("b") = py::none(),
            "CORA's legacy form: Z = [c G] (..., n, 1 + m)")
        // the empty set is a constrained zonotope without generators
        .def_static("empty", &ConZonotope::empty, py::arg("n"),
                    "The empty set of n dimensions: no generators and the constraint 0 = 1")
        // the stored data, one generator per row
        .def_property_readonly(
            "c", [](const ConZonotope &Z) { return matrix(Z.c()); }, "The stored center c (..., n)")
        .def_property_readonly(
            "generators", [](const ConZonotope &Z) { return matrix(Z.generators()); },
            "The generators (..., m, n), one per row")
        .def_property_readonly(
            "A", [](const ConZonotope &Z) { return matrix(Z.A()); },
            "The constraint matrix (..., p, m)")
        .def_property_readonly(
            "b", [](const ConZonotope &Z) { return values(Z.b()); },
            "The constraint offset (..., p)")
        // properties
        .def("is_bounded", &ConZonotope::is_bounded, "Always true")
        .def("is_full_dim", &ConZonotope::is_full_dim, py::arg("tol") = py::none(),
             "Whether the set has a nonempty interior")
        .def(
            "is_full_dim_subspace",
            [](const ConZonotope &Z, Tol tol) {
                const auto [res, subspace] = Z.is_full_dim_subspace(tol);
                // the full-dimensional subspace
                return py::make_tuple(res, matrix(subspace));
            },
            py::arg("tol") = py::none(),
            "(res, subspace): is_full_dim and a basis (n, r) of the span")
        .def(
            "contains",
            [](const ConZonotope &Z, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Zonotope>(S))
                    return Z.contains(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return Z.contains(py::cast<Interval>(S), method, tol);
                return Z.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the set contains the points (N, n), a zonotope or a box; method 'exact'")
        .def_static("origin", &ConZonotope::origin, py::arg("n"), "The set {0} of n dimensions")
        // a random set with its constraints
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension, const py::object &center,
               std::optional<int64_t> nr_generators, std::optional<int64_t> nr_constraints) {
                return ConZonotope::generate_random(rng, dimension,
                                                    optional_point(center, "center"), nr_generators,
                                                    nr_constraints);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("nr_generators") = py::none(), py::arg("nr_constraints") = py::none(),
            "A random set: dimension (default that of center, else 1..10), center, nr_generators "
            "(default 2 * dimension) and nr_constraints (default random)")
        // the conversions of a constrained zonotope
        .def("zonotope", &ConZonotope::zonotope, py::arg("method") = "nullSpace",
             "A zonotope that contains the set; method 'nullSpace' (default) or 'reduce'")
        // the other forms of the same set
        .def("zono_bundle", &ConZonotope::zono_bundle, "The same set as a zonotope bundle")
        .def("polytope", &ConZonotope::polytope, "The same set in halfspace form")
        // random points of either type
        .def(
            "rand_point",
            [](const ConZonotope &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard' or 'extreme'")
        .def(
            "plus",
            [](const ConZonotope &Z, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return Z.plus(con_zonotope_of(S));
                // sums
                return Z.plus(point_of(S, "the point"));
            },
            py::arg("S"),
            "The Minkowski sum with a constrained zonotope, a zonotope, a box or a point")
        .def(
            "reduce",
            [](const ConZonotope &Z, int order, const std::string &method) {
                return Z.reduce(order, method);
            },
            py::arg("order") = 1, py::arg("method") = "girard",
            "A set that encloses Z with about order * dim generators (Girard's rule on [G; A])")
        .def(
            "quad_map",
            [](const ConZonotope &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "An enclosure of (x' Q[i] x) for x in Z; Q[i] are (n, n) matrices")
        .def(
            "quad_map",
            [](const ConZonotope &Z, const ConZonotope &Z2, const py::list &Q) {
                // quadratic maps
                return Z.quad_map(Z2, matrix_list_of(Q));
            },
            py::arg("Z2"), py::arg("Q"), "An enclosure of (x1' Q[i] x2) for x1 in Z, x2 in Z2")
        .def("rescale", &ConZonotope::rescale, py::arg("method") = "exact",
             "The same set with every factor scaled to its range; method 'exact' or 'iter'")
        .def("representsa", &ConZonotope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the set is also a set of the CORA type ('origin', 'point', 'interval', "
             "'zonotope', 'emptySet', ...)")
        .def(
            "isequal",
            [](const ConZonotope &Z, const py::object &S, Tol tol) {
                if (py::isinstance<Interval>(S)) return Z.isequal(py::cast<Interval>(S), tol);
                return Z.isequal(con_zonotope_of(S), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether S (a constrained zonotope, a zonotope or a box) is the same set, up to tol")
        .def(
            "is_intersecting",
            [](const ConZonotope &Z, const py::object &S, const std::string &method, Tol tol) {
                // intersection with sets or points
                if (py::isinstance<ContSet>(S))
                    return Z.is_intersecting(con_zonotope_of(S), method, tol);
                return Z.is_intersecting(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether Z and a set or points (N, n) intersect; 'exact' (default) or 'approx'")
        .def("split", py::overload_cast<>(&ConZonotope::split, py::const_),
             "One pair of halves of the set cut at the box center per coordinate")
        .def("split", py::overload_cast<int64_t>(&ConZonotope::split, py::const_), py::arg("N"),
             "The halves of the set cut at the center of the box in coordinate N")
        .def(
            "unite",
            [](const ConZonotope &Z, const py::object &S, const std::string &method,
               const std::optional<int> &order) {
                if (py::isinstance<py::list>(S) || py::isinstance<py::tuple>(S)) {
                    std::vector<ConZonotope> others;
                    for (const py::handle &o : S) others.push_back(con_zonotope_of(o));
                    return Z.unite(others, method, order);
                }
                if (py::isinstance<ContSet>(S)) return Z.unite(con_zonotope_of(S), method, order);
                // union
                return Z.unite(point_of(S, "the point"), method, order);
            },
            py::arg("S"), py::arg("method") = "linprog", py::arg("order") = py::none(),
            "A set without constraints that contains the union with S (a set, a point or a list)")
        .def(
            "mink_diff",
            [](const ConZonotope &Z, const py::object &S2,
               const std::optional<std::string> &method) {
                if (py::isinstance<ContSet>(S2)) return object_of(Z.mink_diff(set_of(S2), method));
                return py::cast(Z.mink_diff(point_of(S2, "the point")));
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference {x | x + S2 in Z} with a zonotope, a box or a point")
        .def("compact", &ConZonotope::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(),
             "Without the rows 0 = 0 and the generators that are zero and in no constraint")
        .def(
            "cart_prod",
            [](const ConZonotope &Z, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return Z.cart_prod(con_zonotope_of(S));
                // Cartesian products
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"),
            "The Cartesian product with a constrained zonotope, a zonotope, a box or a point")
        .def(
            "intersect",
            [](const ConZonotope &Z, const py::object &S) {
                return Z.intersect(con_zonotope_of(S));
            },
            py::arg("S"), "The intersection with a constrained zonotope, a zonotope or a box")
        .def(
            "con_intersect",
            [](const ConZonotope &Z, const ConZonotope &Z2, const py::object &M) {
                return Z.con_intersect(Z2, tensor_of(M, "M"));
            },
            py::arg("Z2"), py::arg("M"), "The points x of the set with M x in Z2")
        .def(
            "enclose",
            [](const ConZonotope &Z, const py::object &first, const py::object &second) {
                if (second.is_none()) return Z.enclose(py::cast<ConZonotope>(first));
                // enclose with a set or a point
                if (py::isinstance<ConZonotope>(second))
                    return Z.enclose(tensor_of(first, "M"), py::cast<ConZonotope>(second));
                return Z.enclose(tensor_of(first, "M"), point_of(second, "t"));
            },
            py::arg("S"), py::arg("t") = py::none(),
            "Encloses the set and a linear image of it: enclose(Z2), or enclose(M, S) for M Z + S "
            "with a constrained zonotope or a point S")
        .def(
            "convex_hull",
            [](const ConZonotope &Z, const py::object &S, const std::string &method) {
                if (py::isinstance<py::list>(S)) {
                    std::vector<ConZonotope> others;
                    for (const py::handle &o : S) others.push_back(con_zonotope_of(o));
                    return Z.convex_hull(others);
                }
                if (py::isinstance<ContSet>(S)) return Z.convex_hull(con_zonotope_of(S), method);
                return Z.convex_hull(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "exact:Raghuraman",
            "The exact convex hull with a set, a point or a list of constrained zonotopes")
        // the cubic map
        .def(
            "cubic_map",
            [](const ConZonotope &Z, const py::list &T, const std::optional<Indices> &ind) {
                return Z.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k of output i")
        .def(
            "cubic_map",
            [](const ConZonotope &Z, const ConZonotope &Z2, const ConZonotope &Z3,
               const py::list &T, const std::optional<Indices> &ind) {
                return Z.cubic_map(Z2, Z3, matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("Z2"), py::arg("Z3"), py::arg("T"), py::arg("ind") = py::none(),
            "An enclosure of (x1' T[i] x2) x3 for x1 in Z, x2 in Z2, x3 in Z3")
        .def(
            "intersect_strip",
            [](const ConZonotope &Z, const py::object &C, const py::object &phi,
               const py::object &y, const py::object &method) {
                // the strip intersection
                const Tensor Ct = tensor_of(C, "C"), pt = point_of(phi, "phi"),
                             yt = point_of(y, "y");
                if (py::isinstance<py::str>(method))
                    return Z.intersect_strip(Ct, pt, yt, py::cast<std::string>(method));
                if (py::isinstance<py::dict>(method)) {
                    const py::dict d = py::cast<py::dict>(method);
                    const auto field = [&](const char *key) {
                        if (!d.contains(key))
                            CORA_FAIL(Error::wrong_field_value,
                                      std::string("intersect_strip: the observer needs the key '") +
                                          key + "'");
                        return tensor_of(d[key], key);
                    };
                    return Z.intersect_strip(Ct, pt, yt,
                                             {field("E"), field("F"), field("A"), field("C")});
                }
                // the strip intersection with a gain matrix
                return Z.intersect_strip(Ct, pt, yt, tensor_of(method, "the gain"));
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("method") = "normGen",
            "The intersection with |C x - y| <= phi; method: a name, a gain (n, k) or a dict with "
            "the observer matrices E, F, A, C ('wang-FRad')")
        .def_static(
            "approximate_bounds",
            [](const py::object &c, const py::object &G, const py::object &A, const py::object &b,
               const py::object &dr, int num_union_const, const std::string &method, int max_iter,
               bool batch_union, const std::string &order) {
                ConZonotope::BoundsOptions options;
                options.method = method;
                options.order = order;
                options.max_iter = max_iter;
                options.batch_union = batch_union;
                const ConZonotope::Bounds r = ConZonotope::approximate_bounds(
                    point_of(c, "c"), tensor_of(G, "G"), tensor_of(A, "A"), point_of(b, "b"),
                    dr.is_none() ? std::nullopt : std::optional<Tensor>(point_of(dr, "dr")),
                    num_union_const, options);
                // the bounds of a constrained zonotope
                return py::make_tuple(values(r.l), values(r.u), values(r.bl), values(r.bu));
            },
            py::arg("c"), py::arg("G"), py::arg("A"), py::arg("b"), py::arg("dr") = py::none(),
            py::arg("num_union_const") = 1, py::arg("method") = "fourier-motzkin",
            py::arg("max_iter") = 4, py::arg("batch_union") = true, py::arg("order") = "cora",
            "(l, u, bl, bu): bounds of c + G x + [-dr, dr], |x|_inf <= 1, A x <= b for a batch (c "
            "(..., n), G (..., m, n), b (..., p)); the first num_union_const rows are a union; "
            "order 'cora' or 'coralean' (Fourier-Motzkin's sums in CORALean's order)");
}

// ZonoBundle --------------------------------------------------------------------------------------

/// The zonotopes of a Python list: Zonotope objects.
std::vector<Zonotope> zonotopes_of(const py::handle &list) {
    std::vector<Zonotope> out;
    for (const py::handle &o : py::reinterpret_borrow<py::sequence>(list)) {
        if (!py::isinstance<Zonotope>(o))
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "ZonoBundle: the first input argument has to be a list of Zonotope objects.");
        out.push_back(py::cast<Zonotope>(o));
    }
    return out;
}

void bind_zono_bundle(py::module_ &m) {
    py::class_<ZonoBundle, ContSet>(m, "ZonoBundle",
                                    "The intersection of a list of zonotopes (a zonotope bundle).")
        .def(py::init<const ConZonotope &>(), py::arg("cz"), "The bundle of a constrained zonotope")
        .def(py::init<const Polytope &>(), py::arg("P"), "The bundle of a polytope")
        .def(py::init([](const py::object &zonotopes) {
                 // a zonotope or a box is a bundle of one member
                 if (py::isinstance<Zonotope>(zonotopes))
                     return ZonoBundle::from(py::cast<Zonotope>(zonotopes));
                 if (py::isinstance<Interval>(zonotopes))
                     return ZonoBundle::from(py::cast<Interval>(zonotopes));
                 return ZonoBundle(zonotopes_of(zonotopes));
             }),
             py::arg("zonotopes"),
             "The intersection of a list of zonotopes (one dimension, at least one); a zonotope or "
             "a box gives a bundle of one member")
        .def_property_readonly(
            "zonotopes",
            [](const ZonoBundle &bundle) {
                py::list out;
                // the member zonotopes as a list
                for (const Zonotope &Z : bundle.zonotopes()) out.append(Z);
                return out;
            },
            "The member zonotopes")
        .def_property_readonly("parallel_sets", &ZonoBundle::parallel_sets,
                               "The number of member zonotopes")
        .def_static("empty", &ZonoBundle::empty, py::arg("n"),
                    "The empty set of n >= 1 dimensions: two zonotopes {0} and {e_1}")
        // the maps, sums and conversions of a bundle
        .def_static("origin", &ZonoBundle::origin, py::arg("n"), "The set {0} of n dimensions")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension,
               std::optional<int64_t> nr_zonotopes) {
                return ZonoBundle::generate_random(rng, dimension, nr_zonotopes);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("nr_zonotopes") = py::none(),
            "A random bundle of nr_zonotopes (default 2..5) zonotopes with a common point")
        .def("con_zonotope", &ZonoBundle::con_zonotope, "The same set as a constrained zonotope")
        // the other forms of the same set
        .def("zonotope", &ZonoBundle::zonotope, "The member of least volume")
        .def("polytope", &ZonoBundle::polytope, "The intersection of the polytopes of the members")
        // maps and sums
        .def(
            "linear_map",
            [](const ZonoBundle &Z, const py::object &M) {
                return Z.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M Z for a matrix (..., k, n): every member mapped")
        // the sum with a point or a set
        .def(
            "plus",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.plus(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.plus(py::cast<Interval>(S));
                if (py::isinstance<ZonoBundle>(S)) return Z.plus(py::cast<ZonoBundle>(S));
                return Z.plus(point_of(S, "the point"));
            },
            py::arg("S"), "The Minkowski sum with a bundle, a zonotope, a box or a point")
        .def(
            "quad_map",
            [](const ZonoBundle &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), "An enclosure of (x' Q[i] x) for x in Z; Q[i] are (n, n) matrices")
        // fewer generators in every member
        .def(
            "reduce",
            [](const ZonoBundle &Z, int order, const std::string &method) {
                return Z.reduce(order, method);
            },
            py::arg("order") = 1, py::arg("method") = "girard",
            "Every member reduced to about order * dim generators (Girard)")
        // replacing a member, the type of the set, and the pieces of a split
        .def("replace", &ZonoBundle::replace, py::arg("index"), py::arg("Z"),
             "The bundle with member `index` (0-based) replaced by the zonotope Z")
        .def("representsa", &ZonoBundle::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the bundle is also a set of the CORA type ('origin', 'interval', "
             "'emptySet', 'polytope', ...)")
        .def("split", py::overload_cast<>(&ZonoBundle::split, py::const_),
             "One pair of pieces cut at the middle of the box per coordinate")
        .def("split", py::overload_cast<int64_t>(&ZonoBundle::split, py::const_), py::arg("N"),
             "The pieces cut at the middle of coordinate N of the box around the bundle")
        // the union and random points
        .def(
            "unite",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.unite(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.unite(py::cast<Interval>(S));
                return Z.unite(py::cast<ZonoBundle>(S));
            },
            py::arg("S"), "A bundle that contains the union with a bundle, a zonotope or a box")
        // random points of either type
        .def(
            "rand_point",
            [](const ZonoBundle &Z, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(Z.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard' or 'extreme'")
        .def(
            "contains",
            [](const ZonoBundle &Z, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Zonotope>(S))
                    return Z.contains(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return Z.contains(py::cast<Interval>(S), method, tol);
                if (py::isinstance<ZonoBundle>(S))
                    return Z.contains(py::cast<ZonoBundle>(S), method, tol);
                // the points
                return Z.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the bundle contains the points (N, n), a zonotope, a box or a bundle")
        .def(
            "is_intersecting",
            [](const ZonoBundle &Z, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Zonotope>(S))
                    return Z.is_intersecting(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return Z.is_intersecting(py::cast<Interval>(S), method, tol);
                if (py::isinstance<ZonoBundle>(S))
                    return Z.is_intersecting(py::cast<ZonoBundle>(S), method, tol);
                return Z.is_intersecting(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the bundle and the points, zonotope, box or bundle S intersect")
        .def("isequal", &ZonoBundle::isequal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether the bundles are the same set, up to tol")
        // intersection with a zonotope or a box
        .def(
            "intersect",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.intersect(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.intersect(py::cast<Interval>(S));
                return Z.intersect(py::cast<ZonoBundle>(S));
            },
            py::arg("S"),
            "The intersection with a bundle, a zonotope or a box: the members of both")
        .def(
            "cart_prod",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) return Z.cart_prod(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return Z.cart_prod(py::cast<Interval>(S));
                if (py::isinstance<ZonoBundle>(S)) return Z.cart_prod(py::cast<ZonoBundle>(S));
                return Z.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), "The Cartesian product with a bundle, a zonotope, a box or a point")
        // enclose with a set
        .def(
            "enclose",
            [](const ZonoBundle &Z, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(Z).enclose(S2));
            },
            py::arg("S2"), "A bundle that encloses both, member by member")
        .def(
            "enclose",
            [](const ZonoBundle &Z, const py::object &M, const py::object &S) {
                if (py::isinstance<Zonotope>(S))
                    return Z.enclose(tensor_of(M, "the matrix"), py::cast<Zonotope>(S));
                return Z.enclose(tensor_of(M, "the matrix"), py::cast<ZonoBundle>(S));
            },
            py::arg("M"), py::arg("S"),
            "A bundle that encloses Z and M Z + S for a zonotope or a bundle S");
}

// Polytope ----------------------------------------------------------------------------------------

/// The polytope of the vertices (a matrix), the halfspaces (A, b) with the equalities (Ae, be) or
/// a box.
Polytope polytope_of(const py::object &first, const py::object &b, const py::object &Ae,
                     const py::object &be) {
    if (Ae.is_none() != be.is_none())
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Polytope: give the equality matrix and the offset together");
    if (py::isinstance<Interval>(first)) return Polytope(py::cast<Interval>(first));
    if (py::isinstance<EmptySet>(first)) return Polytope(py::cast<EmptySet>(first));
    if (py::isinstance<Fullspace>(first)) return Polytope(py::cast<Fullspace>(first));
    if (b.is_none()) return Polytope(tensor_of(first, "the vertices V"));
    if (Ae.is_none()) return Polytope(tensor_of(first, "A"), point_of(b, "b"));
    return Polytope(tensor_of(first, "A"), point_of(b, "b"), tensor_of(Ae, "Ae"),
                    point_of(be, "be"));
}

/// A polytope from Python: a Polytope, or a box as one.
Polytope polytope_arg(const py::handle &o) {
    if (py::isinstance<Polytope>(o)) return py::cast<Polytope>(o);
    if (py::isinstance<Interval>(o)) return Polytope(py::cast<Interval>(o));
    CORA_FAIL(Error::wrong_value, "cora: expected a Polytope or an Interval");
}

void bind_polytope(py::module_ &m) {
    py::class_<Polytope, ContSet>(
        m, "Polytope", "The polytope {x : A x <= b, Ae x = be} or the hull of vertices V.")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "The polytope of a zonotope")
        .def(py::init<const ConZonotope &>(), py::arg("cz"),
             // the next step of the same case
             "The polytope of a constrained zonotope")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "The polytope of a bundle")
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", "The polytope of a capsule")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "Not supported, see the message")
        .def(py::init([](const py::object &first, const py::object &b, const py::object &Ae,
                         const py::object &be) { return polytope_of(first, b, Ae, be); }),
             py::arg("A"), py::arg("b") = py::none(), py::arg("Ae") = py::none(),
             py::arg("be") = py::none(),
             "Polytope(V): vertices (p, n); Polytope(A, b[, Ae, be]): halfspaces; Polytope(I): a "
             "box")
        .def_static("empty", &Polytope::empty, py::arg("n"), "The empty set of n dimensions")
        .def_static("inf", &Polytope::inf, py::arg("n"), "R^n")
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                // the hull of the points
                return Polytope::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"), "The hull of the points (N, n), one per row, by its extreme points")
        .def_property_readonly(
            "A", [](const Polytope &P) { return matrix(P.A()); },
            "The inequality matrix (..., m, n)")
        .def_property_readonly(
            "b", [](const Polytope &P) { return values(P.b()); }, "The inequality offset (..., m)")
        .def_property_readonly(
            "Ae", [](const Polytope &P) { return matrix(P.Ae()); },
            "The equality matrix (..., me, n)")
        .def_property_readonly(
            "be", [](const Polytope &P) { return values(P.be()); }, "The equality offset (..., me)")
        .def_property_readonly(
            "V", [](const Polytope &P) { return matrix(P.V()); },
            "The vertices (..., p, n), one per row")
        .def(
            "constraints",
            [](const Polytope &P) {
                const Polytope::Constraints C = P.constraints();
                // the halfspaces as a tuple
                return py::make_tuple(matrix(C.A), values(C.b), matrix(C.Ae), values(C.be));
            },
            "(A, b, Ae, be): the halfspaces, from the vertices if need be")
        .def("box", &Polytope::box, "The polytope of the tightest box")
        .def("is_h_rep", &Polytope::is_h_rep, "Whether the halfspace representation is stored")
        .def("is_v_rep", &Polytope::is_v_rep, "Whether the vertex representation is stored")
        .def(
            "center_by",
            [](const Polytope &P, const std::string &method) { return values(P.center(method)); },
            py::arg("method"),
            // the next step of the same case
            "The Chebyshev center ('chebyshev') or the mean of the vertices ('avg')")
        .def(
            "compact",
            [](const Polytope &P, const std::optional<std::string> &method, Tol tol) {
                return P.compact(method.value_or("all"), tol);
            },
            py::arg("method") = py::none(), py::arg("tol") = py::none(),
            "Without redundancy: all (default), A, Ae, aligned, zeros, AtoAe or V")
        .def(
            "con_zonotope",
            [](const Polytope &P, const std::string &method, const std::optional<Interval> &box) {
                // the polytope as a constrained zonotope
                return P.con_zonotope(method, box);
            },
            py::arg("method") = "exact:supportFunc", py::arg("box") = py::none(),
            "The polytope as a constrained zonotope: exact:supportFunc or exact:vertices")
        .def(
            "contains",
            [](const Polytope &P, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<ContSet>(S))
                    return P.contains(py::cast<const ContSet &>(S), method, tol);
                return P.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the polytope contains the points (..., n) or a set")
        .def(
            "intersect",
            [](const Polytope &P, const py::object &S, Tol tol) {
                if (py::isinstance<ContSet>(S)) return P.intersect(polytope_arg(S));
                // intersection with a polytope, a box or a point
                return P.intersect(point_of(S, "the point"), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "The intersection with a polytope, a box or a point")
        .def(
            "cart_prod",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return P.cart_prod(polytope_arg(S));
                return P.cart_prod(point_of(S, "the point"));
            },
            py::arg("S"), "The Cartesian product with a polytope, a box or a point")
        .def(
            "convex_hull",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<ContSet>(S)) return P.convex_hull(polytope_arg(S));
                return P.convex_hull(point_of(S, "the point"));
            },
            py::arg("S"), "The convex hull with a polytope, a box or a point")
        // enclose with a set
        .def(
            "enclose",
            [](const Polytope &P, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(P).enclose(S2));
            },
            py::arg("P2"), "The convex hull of the polytope and P2")
        .def(
            "hausdorff_distance",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<Interval>(S)) return P.hausdorff_distance(py::cast<Interval>(S));
                if (py::isinstance<Polytope>(S)) return P.hausdorff_distance(py::cast<Polytope>(S));
                return P.hausdorff_distance(point_of(S, "the points"));
            },
            py::arg("S"), "The Hausdorff distance to a polytope, a box or the points (N, n)")
        // the second batch: the statics, the queries, the maps and the conversions
        .def_static("origin", &Polytope::origin, py::arg("n"), "The origin of R^n as a polytope")
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension,
               std::optional<int64_t> nr_constraints, std::optional<bool> is_degenerate,
               std::optional<bool> is_bounded) {
                return Polytope::generate_random(rng, dimension, nr_constraints, is_degenerate,
                                                 is_bounded);
            },
            py::arg("rng"), py::arg("dimension") = py::none(),
            py::arg("nr_constraints") = py::none(), py::arg("is_degenerate") = py::none(),
            py::arg("is_bounded") = py::none(),
            "A random polytope; unset properties are drawn from the generator")
        // the queries
        .def("representsa", &Polytope::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the polytope is also a set of the CORA type ('origin', 'point', "
             "'emptySet', 'fullspace', 'interval', 'zonotope', ...)")
        .def("volume", &Polytope::volume, "The volume (0 if it is not full-dimensional)")
        .def(
            "is_full_dim_subspace",
            [](const Polytope &P, Tol tol) {
                const auto [full, subspace] = P.is_full_dim_subspace(tol);
                return py::make_tuple(full, matrix(subspace));
            },
            py::arg("tol") = py::none(),
            "(full, subspace): whether the polytope is full-dimensional, else an orthonormal "
            "basis of the subspace it spans")
        // the comparisons with sets and points
        .def(
            "isequal",
            [](const Polytope &P, const py::object &S, Tol tol) {
                if (py::isinstance<Polytope>(S)) return P.isequal(py::cast<Polytope>(S), tol);
                if (py::isinstance<ContSet>(S)) return P.isequal(py::cast<const ContSet &>(S), tol);
                return P.isequal(point_of(S, "the point"), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether the polytope equals a set or a point")
        // the intersection test by the class of the operand
        .def(
            "is_intersecting",
            [](const Polytope &P, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Polytope>(S))
                    return P.is_intersecting(py::cast<Polytope>(S), method, tol);
                if (py::isinstance<Interval>(S))
                    return P.is_intersecting(py::cast<Interval>(S), method, tol);
                if (py::isinstance<Zonotope>(S))
                    return P.is_intersecting(py::cast<Zonotope>(S), method, tol);
                if (py::isinstance<ConZonotope>(S))
                    return P.is_intersecting(py::cast<ConZonotope>(S), method, tol);
                if (py::isinstance<ZonoBundle>(S))
                    return P.is_intersecting(py::cast<ZonoBundle>(S), method, tol);
                return P.is_intersecting(point_of(S, "the point"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the polytope and a set or a point intersect; type 'exact' or 'approx'")
        // containment in a set, as a method and as the operator
        .def("less_equal", &Polytope::less_equal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether the polytope is a subset of S")
        .def(
            "__le__", [](const Polytope &P, const ContSet &S) { return P.less_equal(S); },
            py::arg("S"), "Whether the polytope is a subset of S")
        // the distance and the sets built from the set
        .def(
            "distance",
            [](const Polytope &P, const py::object &S) -> py::object {
                if (py::isinstance<Polytope>(S)) return py::cast(P.distance(py::cast<Polytope>(S)));
                return values(P.distance(point_of(S, "the points")));
            },
            py::arg("S"), "The distance to a polytope or the signed distance to points (..., n)")
        // the sets built from the set
        .def(
            "unite",
            [](const Polytope &P, const py::object &S) {
                if (py::isinstance<Polytope>(S)) return P.unite(py::cast<Polytope>(S));
                if (py::isinstance<Interval>(S)) return P.unite(py::cast<Interval>(S));
                return P.unite(point_of(S, "the point"));
            },
            py::arg("S"), "The convex hull of the union with a polytope, a box or points")
        // the normal forms and the reductions
        .def("complement", &Polytope::complement, "The union of the complementary halfspaces")
        .def("normalize_constraints", &Polytope::normalize_constraints, py::arg("type") = "b",
             "Rows of unit norm ('A') or of unit offset ('b')")
        .def("reduce_over_domain", &Polytope::reduce_over_domain, py::arg("dom"),
             py::arg("type") = "outer", "Drops the constraints that are inactive on the box dom")
        .def(
            "reduce",
            [](const Polytope &P, int order, const std::string &method,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                // without a generator, a fixed seed gives the same directions every time
                return P.reduce(order, method, rng ? &rng->get() : nullptr);
            },
            py::arg("order") = 1, py::arg("method") = "rand", py::arg("rng") = py::none(),
            "An enclosing polytope with at most order * dim constraints")
        .def(
            "set_difference",
            [](const Polytope &P, const Polytope &S) {
                py::list parts;
                // the pieces of the difference
                for (const Polytope &part : P.set_difference(S)) parts.append(part);
                return parts;
            },
            py::arg("S"), "Polytopes whose union is the set difference (CORA's mldivide)")
        // the conversions and the samples
        .def("zonotope", &Polytope::zonotope, py::arg("method") = "outer",
             "A zonotope that encloses the polytope")
        .def("zono_bundle", &Polytope::zono_bundle, "The polytope as a zonotope bundle")
        .def("ellipsoid", &Polytope::ellipsoid, py::arg("method") = "outer",
             "An ellipsoid that encloses the polytope")
        .def(
            "rand_point",
            [](const Polytope &P, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(P.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard' or 'extreme'");
}

// Ellipsoid ---------------------------------------------------------------------------------------

/// The measurement model of the method of Liu from a Python dict with the keys V and bar_V.
Ellipsoid::StripMeasurement strip_measurement_of(const py::handle &o) {
    if (!py::isinstance<py::dict>(o))
        CORA_FAIL(Error::wrong_value, "intersect_strip: the method 'Liu2016' takes a dict with "
                                      "the matrices V and bar_V as the width");
    const py::dict d = py::cast<py::dict>(o);
    for (const char *key : {"V", "bar_V"})
        if (!d.contains(key))
            CORA_FAIL(Error::wrong_field_value,
                      std::string("intersect_strip: the model needs the key '") + key + "'");
    return {tensor_of(d["V"], "V"), tensor_of(d["bar_V"], "bar_V")};
}

/// An ellipsoid from a Python value: the ellipsoid itself.
Ellipsoid ellipsoid_of(const py::handle &o) { return py::cast<Ellipsoid>(o); }

void bind_polygon(py::module_ &m) {
    py::class_<Polygon, ContSet>(m, "Polygon", "A region of the plane: the union of convex pieces.")
        .def(py::init([](const py::object &V) {
                 // a set by its outline, a list of convex pieces, or a boundary (p, 2)
                 if (py::isinstance<ContSet>(V)) return Polygon::from(set_of(V));
                 if (py::isinstance<py::list>(V) || py::isinstance<py::tuple>(V)) {
                     const py::sequence items = py::reinterpret_borrow<py::sequence>(V);
                     if (py::len(items) == 0 || py::isinstance<Polytope>(items[0])) {
                         std::vector<Polytope> pieces;
                         for (const py::handle &P : items) pieces.push_back(py::cast<Polytope>(P));
                         return Polygon(pieces);
                     }
                 }
                 return Polygon(matrix_of(V, "the boundary"));
             }),
             py::arg("V"),
             "Polygon(V): the region inside the boundary (p, 2), NaN rows between regions; "
             "Polygon([P1, P2]): the union of convex polytopes; Polygon(S): a 2-D set")
        .def_static("empty", &Polygon::empty, py::arg("n") = 2, "The empty polygon (n = 2)")
        .def_property_readonly(
            "pieces",
            [](const Polygon &pgon) {
                py::list out;
                // the convex pieces as vertex polytopes
                for (const Polytope &P : pgon.pieces()) out.append(P);
                return out;
            },
            "The convex pieces, vertex polytopes (k, 2)")
        .def_property_readonly("num_pieces", &Polygon::num_pieces, "The number of pieces")
        // the hull, the pieces and the area
        .def("convex_hull", &Polygon::convex_hull, "The convex hull of the pieces, a polytope")
        .def("polytope", &Polygon::polytope, "The convex hull of the pieces, a polytope")
        .def("split_into_convex_sets", &Polygon::split_into_convex_sets,
             "The convex pieces, a list of polytopes")
        .def("triangulation", &Polygon::triangulation,
             "Triangles that cover the polygon without overlap")
        .def("volume", &Polygon::volume, "The area of the region")
        .def("is_convex", &Polygon::is_convex, "Whether one piece holds all (sufficient only)")
        // the predicates
        .def(
            "contains",
            [](const Polygon &pgon, const py::object &p, Tol tol) {
                return pgon.contains(point_of(p, "the points"), tol);
            },
            py::arg("p"), py::arg("tol") = py::none(), "Whether all points (..., 2) lie inside")
        .def("is_intersecting", &Polygon::is_intersecting, py::arg("S"),
             py::arg("tol") = py::none(), "Whether the polygons share a point")
        .def("isequal", &Polygon::isequal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether the pieces cover each other (sufficient for the same region)")
        .def("representsa", &Polygon::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the polygon is of the type: 'emptySet' or 'polygon'")
        // the Boolean operations and sums
        .def("unite", &Polygon::unite, py::arg("S"), "The union: the pieces of both")
        .def("intersect", &Polygon::intersect, py::arg("S"), "The intersection, by clipping")
        .def("set_difference", &Polygon::set_difference, py::arg("S"),
             "The points of this polygon outside S, by clipping")
        .def("linear_combination", &Polygon::linear_combination, py::arg("S"),
             "The convex hulls of every pair of pieces")
        // the sum with a polygon or a point
        .def(
            "plus",
            [](const Polygon &pgon, const py::object &S) {
                if (py::isinstance<Polygon>(S)) return pgon.plus(py::cast<Polygon>(S));
                return pgon.plus(point_of(S, "the point"));
            },
            py::arg("S"), "The Minkowski sum with a polygon or a point (2)");
}

void bind_ellipsoid(py::module_ &m) {
    py::class_<Ellipsoid, ContSet>(m, "Ellipsoid",
                                   "The ellipsoid {x : (x - q)' Q^+ (x - q) <= 1} of the shape "
                                   "matrix Q and the center q.")
        .def(py::init<const Interval &, const std::string &>(), py::arg("I"),
             py::arg("method") = "outer", "An ellipsoid that holds a box; method 'outer'")
        .def(py::init<const Zonotope &, const std::string &>(), py::arg("Z"),
             py::arg("method") = "outer:norm_bnd",
             "An ellipsoid that holds a zonotope of n independent generators")
        // a shape matrix alone is centered at 0 (an array as tol fails here: the next form)
        .def(py::init<const Polytope &, const std::string &>(), py::arg("P"),
             py::arg("method") = "outer", "An ellipsoid that holds (or lies in) a polytope")
        .def(py::init<const Capsule &, const std::string &>(), py::arg("C"),
             py::arg("method") = "exact", "An ellipsoid that holds a capsule")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "Not supported, see the message")
        .def(py::init(
                 [](const py::object &Q, Tol tol) { return Ellipsoid(tensor_of(Q, "Q"), tol); }),
             py::arg("Q"), py::arg("tol") = py::none(), "shape matrix Q (..., n, n) around 0")
        // the center first, as every set
        .def(py::init([](const py::object &q, const py::object &Q, Tol tol) {
                 return Ellipsoid(point_of(q, "the center"), tensor_of(Q, "Q"), tol);
             }),
             py::arg("q"), py::arg("Q"), py::arg("tol") = py::none(),
             "center q (..., n) and shape matrix Q (..., n, n); tol bounds the asymmetry and the "
             "negative eigenvalues of Q")
        .def_static("empty", &Ellipsoid::empty, py::arg("n"), "The empty ellipsoid of n dimensions")
        .def_static("origin", &Ellipsoid::origin, py::arg("n"),
                    "The ellipsoid that is the origin of R^n")
        // a random ellipsoid
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               bool is_degenerate) {
                return Ellipsoid::generate_random(
                    rng, dimension,
                    center.is_none() ? std::nullopt
                                     : std::optional<Tensor>(point_of(center, "center")),
                    is_degenerate);
            },
            // the next step of the same case
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("is_degenerate") = false,
            "A random ellipsoid: the dimension (default that of center, else random in 1..30), "
            "whether Q is singular, and the center")
        .def(
            "rand_point",
            [](const Ellipsoid &E, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(E.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (N, n); type 'standard', 'uniform' or 'extreme'")
        // small queries: NaN, semi-axes, volume and equality
        .def("isnan", &Ellipsoid::isnan, "Whether the ellipsoid holds NaN: always False")
        .def(
            "semi_axes", [](const Ellipsoid &E, int64_t i) { return values(E.semi_axes(i)); },
            py::arg("i") = 1, "The semi-axes (..., i): the roots of the i largest eigenvalues of Q")
        .def(
            "ball_radius", [](const Ellipsoid &E) { return values(E.ball_radius()); },
            "The radius of the ball around the center that holds the ellipsoid (...)")
        // the empty members
        .def("is_empty", &Ellipsoid::is_empty, "Whether the ellipsoid is empty")
        .def_property_readonly(
            "empty_mask",
            [](const Ellipsoid &E) {
                const Shape q = E.q().shape();
                return empty_mask_array(E.empty_mask(),
                                        Shape(std::vector<int64_t>(q.begin(), q.end() - 1)));
            },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def(
            "volume", [](const Ellipsoid &E) { return values(E.volume()); }, "The volume (...)")
        .def(
            "isequal",
            [](const Ellipsoid &E, const Ellipsoid &S, Tol tol) { return E.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether the ellipsoids are equal up to tol, or both empty")
        // the distance of points, the intersection tests and the sums
        .def(
            "distance",
            [](const Ellipsoid &E, const py::object &p) {
                return values(E.distance(point_of(p, "the points")));
            },
            py::arg("p"), "(x - q)' Q^-1 (x - q) - 1 for the points p (..., n): negative inside")
        // meeting points or an ellipsoid
        .def(
            "is_intersecting",
            [](const Ellipsoid &E, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Ellipsoid>(S))
                    return py::bool_(E.is_intersecting(ellipsoid_of(S), method, tol));
                return values(E.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the ellipsoid meets an ellipsoid (one a point) or contains the points (..., "
            "n)")
        // the Minkowski sum
        .def(
            "plus",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.plus(ellipsoid_of(S), method);
                return E.plus(point_of(S, "the vector"));
            },
            py::arg("S"), py::arg("method") = "outer:halder",
            "The Minkowski sum with a vector or an ellipsoid (the enclosure of Halder)")
        // differences and unions
        .def(
            "mink_diff",
            [](const Ellipsoid &E, const py::object &S2, const std::optional<std::string> &) {
                // one algorithm: the method of the base class is accepted and not needed
                if (py::isinstance<Ellipsoid>(S2)) return E.mink_diff(ellipsoid_of(S2));
                return E.mink_diff(point_of(S2, "the vector"));
            },
            py::arg("S2"), py::arg("method") = py::none(),
            "The Minkowski difference with a vector or an ellipsoid")
        .def(
            "unite",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.unite(ellipsoid_of(S), method);
                return E.unite(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "outer",
            "An ellipsoid that holds the union with an ellipsoid or a point")
        .def("convex_hull", &Ellipsoid::convex_hull, py::arg("S"),
             "An ellipsoid that holds the convex hull with S")
        // the parallelotope around or inside the ellipsoid
        .def("zonotope", &Ellipsoid::zonotope, py::arg("method") = "outer:box",
             py::arg("number_of_generators") = py::none(),
             "A zonotope that holds ('outer:box') or lies in ('inner:box') the ellipsoid")
        .def_property_readonly(
            "Q", [](const Ellipsoid &E) { return matrix(E.Q()); }, "The shape matrix Q (..., n, n)")
        .def_property_readonly(
            "q", [](const Ellipsoid &E) { return values(E.q()); }, "The center q (..., n)")
        .def_property_readonly("tol", &Ellipsoid::tol, "The tolerance of the object")
        .def("is_bounded", &Ellipsoid::is_bounded, "Always true")
        .def("is_full_dim", &Ellipsoid::is_full_dim, py::arg("tol") = py::none(),
             "Whether the shape matrix has full rank; tol replaces the tolerance of the object")
        .def(
            "generators", [](const Ellipsoid &E) { return matrix(E.generators()); },
            "The generators (..., n, n), one per row, with G' G = Q")
        // the generators and the norm of the ellipsoid
        .def(
            "ellipsoid_norm",
            [](const Ellipsoid &E, const py::object &p) {
                return values(E.ellipsoid_norm(point_of(p, "p")));
            },
            py::arg("p"), "The norm of p whose unit ball is the ellipsoid shifted to the origin")
        .def("is_bigger", &Ellipsoid::is_bigger, py::arg("E2"), "Whether E2 - q2 lies in E - q")
        .def(
            "is_bad_dir",
            [](const Ellipsoid &E, const Ellipsoid &E2, const py::object &L) {
                return E.is_bad_dir(E2, tensor_of(L, "L"));
            },
            py::arg("E2"), py::arg("L"),
            "For every row of L (k, n) whether it is a bad direction of the Minkowski difference")
        .def_static(
            "enclose_points",
            [](const py::object &points, const std::string &method) {
                // an ellipsoid around points
                return Ellipsoid::enclose_points(point_of(points, "the points"), method);
            },
            py::arg("points"), py::arg("method") = "cov",
            "An ellipsoid that contains the points (p, n), one per row; method 'cov'")
        .def(
            "intersect_strip",
            [](const Ellipsoid &E, const py::object &C, const py::object &phi, const py::object &y,
               double sigma_sq_prev, const std::optional<std::string> &method) {
                const bool liu = py::isinstance<py::dict>(phi);
                if (method && *method != (liu ? "Liu2016" : "Gollamudi1996"))
                    CORA_FAIL(Error::wrong_value,
                              "intersect_strip: the method '" + *method +
                                  "' does not go with this width (a number: 'Gollamudi1996', "
                                  "a dict of V and bar_V: 'Liu2016')");
                const Tensor Ct = tensor_of(C, "C"), yt = point_of(y, "y");
                const auto result =
                    liu ? E.intersect_strip(Ct, strip_measurement_of(phi), yt, sigma_sq_prev)
                        : E.intersect_strip(Ct, py::cast<double>(phi), yt, sigma_sq_prev);
                // the strip intersection returns the ellipsoid and its sigma
                return py::make_tuple(result.first, result.second);
            },
            py::arg("C"), py::arg("phi"), py::arg("y"), py::arg("sigma_sq_prev") = 0.0,
            py::arg("method") = py::none(),
            "(E2, sigma_sq): an ellipsoid with the intersection with the strip |C x - y| <= phi "
            "(method 'Gollamudi1996', a number phi) or the measurement model {V, bar_V} "
            "(method 'Liu2016')")
        .def(
            "intersect",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.intersect(ellipsoid_of(S), method);
                return E.intersect(point_of(S, "the point"));
            },
            py::arg("S"), py::arg("method") = "outer",
            "The intersection with an ellipsoid or a point (an ellipsoid with Q = 0 or empty)")
        .def(
            "cart_prod",
            [](const Ellipsoid &E, const py::object &S, const std::string &method) {
                if (py::isinstance<Ellipsoid>(S)) return E.cart_prod(ellipsoid_of(S), method);
                // Cartesian product with an ellipsoid or a point
                return E.cart_prod(point_of(S, "the point"), method);
            },
            py::arg("S"), py::arg("method") = "outer",
            "The Cartesian product with an ellipsoid (of the bounding boxes) or a point (exact)")
        .def(
            "contains",
            [](const Ellipsoid &E, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(E.contains(py::cast<Zonotope>(S), method, tol));
                // the next step of the same case
                if (py::isinstance<Interval>(S))
                    return py::bool_(E.contains(py::cast<Interval>(S), method, tol));
                if (py::isinstance<Ellipsoid>(S))
                    return py::bool_(E.contains(ellipsoid_of(S), method, tol));
                return values(E.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the ellipsoid contains the points (..., n), a zonotope, a box or an ellipsoid")
        // the ellipsoid enclosing an ellipsoid or a set
        .def(
            "enclose",
            [](const Ellipsoid &E, const ContSet &S2) {
                // enclose with an ellipsoid or a set
                if (S2.class_id() == ClassId::ellipsoid)
                    return object_of(Set(E.enclose(static_cast<const Ellipsoid &>(S2))));
                return object_of(static_cast<const ContSet &>(E).enclose(S2));
            },
            py::arg("S2"), "The outer union of E and S2; needs an SDP solver")
        .def(
            "enclose",
            [](const Ellipsoid &E, const py::object &M, const Ellipsoid &Eplus) {
                return E.enclose(tensor_of(M, "the matrix"), Eplus);
            },
            py::arg("M"), py::arg("Eplus"),
            "The outer union of E and M Eplus (CORA's code); needs an SDP solver");
}

// Capsule -----------------------------------------------------------------------------------------


void bind_capsule(py::module_ &m) {
    py::class_<Capsule, ContSet>(m, "Capsule",
                                 "The capsule: the points within r of the segment c - g .. c + g.")
        .def(py::init<const Interval &>(), py::arg("I"), "A capsule that holds a box")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A capsule that holds a zonotope")
        .def(py::init([](const py::object &c, const py::object &g, const py::object &r) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor generator =
                     g.is_none() ? center.zeros_like() : point_of(g, "the generator");
                 if (r.is_none()) return Capsule(center, generator);
                 if (is_number(r)) return Capsule(center, generator, py::cast<double>(r));
                 // the radius is absent, a number or an array of the batch shape
                 return Capsule(center, generator, tensor_of(r, "the radius"));
             }),
             py::arg("c"), py::arg("g") = py::none(), py::arg("r") = py::none(),
             "center c (..., n), generator g (..., n; default 0) and radius r (default 0)")
        .def_static("empty", &Capsule::empty, py::arg("n"),
                    "The empty capsule of n dimensions, flagged in empty_mask")
        .def_static("origin", &Capsule::origin, py::arg("n"),
                    "The capsule that is the origin of R^n")
        // a random capsule
        .def_static(
            "generate_random",
            [](cora::Rng &rng, const std::optional<int64_t> &dimension, const py::object &center,
               const std::optional<double> &radius) {
                return Capsule::generate_random(rng, dimension, optional_point(center, "center"),
                                                radius);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("center") = py::none(),
            py::arg("radius") = py::none(),
            "A random capsule: the dimension (default that of center, else random in 1..10), the "
            "center and the radius (default random in [0, 5])")
        .def(
            "rand_point",
            [](const Capsule &C, int64_t N, cora::Rng &rng, const std::string &type) {
                return matrix(C.rand_point(N, rng, type));
            },
            py::arg("N"), py::arg("rng"), py::arg("type") = "standard",
            "N random points as rows (..., N, n); type 'standard' or 'extreme'")
        // small queries: NaN, radius, volume and the type
        .def("isnan", &Capsule::isnan, "Whether the capsule holds NaN: always False")
        .def(
            "ball_radius", [](const Capsule &C) { return values(C.ball_radius()); },
            "The radius of a ball around the center that holds the capsule: |g| + r")
        // the volume and the type
        .def(
            "volume", [](const Capsule &C) { return values(C.volume()); }, "The volume")
        .def("representsa", &Capsule::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the capsule is also a set of the CORA type ('point', 'zonotope', ...)")
        .def(
            "plus",
            [](const Capsule &C, const py::object &S) {
                if (py::isinstance<Capsule>(S)) return C.plus(py::cast<Capsule>(S));
                if (py::isinstance<Interval>(S)) return C.plus(py::cast<Interval>(S));
                if (py::isinstance<Zonotope>(S)) return C.plus(py::cast<Zonotope>(S));
                return C.plus(point_of(S, "the vector"));
            },
            py::arg("S"), "The Minkowski sum with a capsule, a box, a zonotope or a vector")
        // conversions
        .def("zonotope", &Capsule::zonotope, "A zonotope that holds the capsule")
        .def("ellipsoid", &Capsule::ellipsoid, py::arg("method") = "exact",
             "The ellipsoid of a capsule without generator")
        .def("polytope", &Capsule::polytope, py::arg("method") = "exact",
             "The polytope of the capsule: exact for a segment, 'outer' for the rest")
        .def_static(
            "enclose_points",
            [](const py::object &points) {
                return Capsule::enclose_points(point_of(points, "the points"));
            },
            py::arg("points"),
            "A capsule that contains the points (..., N, n): mean, farthest point, largest "
            "distance from the axis")
        .def_property_readonly(
            "c", [](const Capsule &C) { return matrix(C.c()); }, "The stored center c (..., n)")
        // the stored center, generator and radius of the capsule
        .def_property_readonly(
            "generator", [](const Capsule &C) { return matrix(C.generator()); },
            "The generator g (..., n)")
        .def_property_readonly(
            "r", [](const Capsule &C) { return values(C.r()); },
            "The radius r (...); is_empty() tells the empty capsule")
        // the empty members
        .def("is_empty", &Capsule::is_empty,
             "Whether the capsule is empty (of a batch: every member)")
        .def_property_readonly(
            "empty_mask",
            [](const Capsule &C) { return empty_mask_array(C.empty_mask(), C.r().shape()); },
            "Which members of the batch are empty, a bool array of the batch shape")
        .def(
            "isequal",
            [](const Capsule &C, const Capsule &S, Tol tol) { return C.isequal(S, tol); },
            py::arg("S"), py::arg("tol") = py::none(),
            // the next step of the same case
            "Whether the capsules are equal up to tol, or both empty")
        .def(
            "contains",
            [](const Capsule &C, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Capsule>(S))
                    return py::bool_(C.contains(py::cast<Capsule>(S), method, tol));
                if (py::isinstance<Zonotope>(S))
                    return py::bool_(C.contains(py::cast<Zonotope>(S), method, tol));
                if (py::isinstance<Interval>(S))
                    return py::bool_(C.contains(py::cast<Interval>(S), method, tol));
                // containment of points or sets
                return values(C.contains(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the capsule contains the points (N, n), a capsule, a zonotope or a box")
        .def(
            "is_intersecting",
            [](const Capsule &C, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
                if (py::isinstance<Capsule>(S))
                    return py::bool_(C.is_intersecting(py::cast<Capsule>(S), method, tol));
                return values(C.is_intersecting(point_of(S, "the points"), method, tol));
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether the capsule meets a capsule or contains the points (N, n), up to tol")
        .def("convex_hull", &Capsule::convex_hull, py::arg("S"),
             "A capsule that encloses the capsule and S");
}

// PolyZonotope ------------------------------------------------------------------------------------

/// The exponent matrix E (p, h) of Python, as one column of p exponents per generator.
Exponents exponents_from_python(const py::object &E, std::size_t generators) {
    if (E.is_none()) {
        // CORA's default: the identity, a factor per generator
        Exponents out(generators, std::vector<int>(generators, 0));
        for (std::size_t j = 0; j < generators; ++j) out[j][j] = 1;
        return out;
    }
    const py::object rows = py::hasattr(E, "tolist") ? E.attr("tolist")() : py::object(E);
    const auto matrix = py::cast<std::vector<std::vector<int64_t>>>(rows);
    Exponents out(generators);
    for (std::size_t j = 0; j < generators; ++j)
        for (const auto &row : matrix) {
            if (row.size() != generators)
                CORA_FAIL(Error::wrong_input_in_constructor,
                          "PolyZonotope: E needs one column per generator of G");
            out[j].push_back(int(row[j]));
        }
    return out;
}

/// The tensor of an optional generator matrix: none is a matrix without columns.
Tensor generators_from_python(const py::object &G, const Tensor &c, const char *what) {
    // a missing matrix has no row and the dimension of the center (n)
    return G.is_none() ? c.zeros_like({0, c.shape().back()}) : tensor_of(G, what);
}

void bind_poly_zonotope(py::module_ &m) {
    py::class_<PolyZonotope, ContSet>(
        m, "PolyZonotope",
        "The polynomial zonotope c + sum_j (prod_i a_i^E[i,j]) G[:,j] "
        "+ GI b with factors a_i, b in [-1, 1].")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A zonotope: its generators are dependent")
        .def(py::init<const Interval &>(), py::arg("I"), "A box: a dependent generator per axis")
        .def(py::init<const ConZonotope &>(), py::arg("cz"), "Not supported, see the message")
        .def(py::init<const Capsule &>(), py::arg("C"), "Not supported, see the message")
        .def(py::init<const Ellipsoid &>(), py::arg("E"), "Not supported, see the message")
        .def(py::init<const Polytope &>(), py::arg("P"), "Not supported, see the message")
        .def(py::init<const ZonoBundle &>(), py::arg("zB"), "Not supported, see the message")
        .def(py::init([](const py::object &c, const py::object &G, const py::object &GI,
                         const py::object &E, const py::object &id) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor dependent = generators_from_python(G, center, "G");
                 const auto h = std::size_t(dependent.shape()[0]);
                 // the exponents, and the identifiers 1..p unless they are given
                 Exponents exps = exponents_from_python(E, h);
                 std::vector<int64_t> ids;
                 if (id.is_none()) {
                     const std::size_t p = exps.empty() ? 0 : exps.front().size();
                     for (std::size_t i = 0; i < p; ++i) ids.push_back(int64_t(i) + 1);
                 } else {
                     ids = py::cast<std::vector<int64_t>>(id);
                 }
                 return PolyZonotope(center, dependent, generators_from_python(GI, center, "GI"),
                                     std::move(exps), std::move(ids));
             }),
             py::arg("c"), py::arg("G") = py::none(), py::arg("GI") = py::none(),
             py::arg("E") = py::none(), py::arg("id") = py::none(),
             "center c (n), dependent generators G (h, n), independent generators GI (q, n), "
             "exponents E (p, h; default the identity) and identifiers id (p; default 1..p)")
        // the stored parts as arrays
        .def_property_readonly(
            "c", [](const PolyZonotope &P) { return matrix(P.center()); }, "The center c (n)")
        .def_property_readonly(
            "G", [](const PolyZonotope &P) { return matrix(P.generators()); },
            "The dependent generators G (h, n), one per row")
        .def_property_readonly(
            "GI", [](const PolyZonotope &P) { return matrix(P.independent_generators()); },
            "The independent generators GI (q, n), one per row")
        // the exponents as the matrix E (p, h) of CORA
        .def_property_readonly(
            "E",
            [](const PolyZonotope &P) {
                const auto p = P.num_factors(), h = P.num_dependent();
                py::array_t<int64_t> out({p, h});
                auto view = out.mutable_unchecked<2>();
                for (int64_t i = 0; i < p; ++i)
                    for (int64_t j = 0; j < h; ++j)
                        view(i, j) = P.exponents()[std::size_t(j)][std::size_t(i)];
                return out;
            },
            "The exponent matrix E (p, h)")
        .def_property_readonly(
            "id", [](const PolyZonotope &P) { return P.ids(); }, "The identifiers (p)")
        // the C++ names of the same parts (the CORA names above stay as aliases)
        .def_property_readonly(
            "center", [](const PolyZonotope &P) { return matrix(P.center()); },
            "The center (n), as c")
        .def_property_readonly(
            "generators", [](const PolyZonotope &P) { return matrix(P.generators()); },
            "The dependent generators (h, n), one per row, as G")
        .def_property_readonly(
            "independent_generators",
            [](const PolyZonotope &P) { return matrix(P.independent_generators()); },
            "The independent generators (q, n), one per row, as GI")
        // the next step of the same case
        .def_property_readonly(
            "exponents", [](const py::object &P) -> py::object { return P.attr("E"); },
            "The exponent matrix (p, h), as E")
        .def_property_readonly(
            "ids", [](const PolyZonotope &P) { return P.ids(); }, "The identifiers (p), as id")
        .def_property_readonly("num_dependent", &PolyZonotope::num_dependent,
                               "The number h of dependent generators")
        .def_property_readonly("num_factors", &PolyZonotope::num_factors, "The number p of factors")
        .def("compact_gens", &PolyZonotope::compact_gens,
             "The dependent generators of equal exponents added into one")
        .def_static("origin", &PolyZonotope::origin, py::arg("n"), "The set {0} of n dimensions")
        // the conversion, the sums and the maps
        .def("zonotope", &PolyZonotope::zonotope, "A zonotope that holds the set")
        .def(
            "plus",
            [](const PolyZonotope &P, const py::object &S) {
                if (py::isinstance<PolyZonotope>(S)) return P.plus(py::cast<PolyZonotope>(S));
                if (py::isinstance<Zonotope>(S)) return P.plus(py::cast<Zonotope>(S));
                if (py::isinstance<Interval>(S)) return P.plus(py::cast<Interval>(S));
                return P.plus(point_of(S, "the point"));
            },
            py::arg("S"),
            "The sum with a zonotope, a box or a point (they join the independent part) or with a "
            "polynomial zonotope (on factors of its own)")
        // the sum with shared factors, and the maps
        .def("exact_plus", &PolyZonotope::exact_plus, py::arg("S"),
             "The sum in which equal identifiers are one factor")
        .def(
            "linear_map",
            [](const PolyZonotope &P, const py::object &M) {
                if (py::isinstance<Interval>(M)) return P.linear_map(py::cast<Interval>(M));
                return P.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M * P for a matrix, or [M] * P for an interval matrix")
        // the hull, the product and the reduction
        .def(
            "enclose",
            [](const PolyZonotope &P, const ContSet &S) {
                return P.enclose(dynamic_cast<const PolyZonotope &>(S));
            },
            py::arg("S"),
            "A polynomial zonotope that holds the segments between the points of both")
        .def("cart_prod", &PolyZonotope::cart_prod, py::arg("Z"),
             "The Cartesian product with a zonotope (its generators are independent)")
        .def("reduce", &PolyZonotope::reduce, py::arg("order") = 1,
             "A set with at most order * dim generators that holds the set (Girard)")
        // the quadratic map
        .def(
            "quad_map",
            [](const PolyZonotope &P, const std::vector<py::object> &Q) {
                // the matrices Q[i] of the map
                std::vector<Tensor> matrices;
                matrices.reserve(Q.size());
                for (const py::object &q : Q) matrices.push_back(tensor_of(q, "a matrix of Q"));
                return P.quad_map(matrices);
            },
            py::arg("Q"), "The image under z_i = x' Q[i] x")
        // the matrix product and the polynomial
        .def("matrix_map", &PolyZonotope::matrix_map, py::arg("S"), py::arg("n"), py::arg("k"),
             py::arg("m"), "The product of two sets that hold n x k and k x m matrices by column")
        .def(
            "polynomial_map",
            [](const PolyZonotope &P, const py::object &coeff, const py::object &E) {
                const Tensor C = tensor_of(coeff, "coeff");
                return P.polynomial_map(C, exponents_from_python(E, std::size_t(C.shape()[1])));
            },
            py::arg("coeff"), py::arg("E"),
            "The image under z_i = sum_t coeff[i, t] prod_j x_j^E[j, t]")
        // cubic map
        .def(
            "cubic_map",
            [](const PolyZonotope &P, const py::list &T, const std::optional<Indices> &ind) {
                return P.cubic_map(matrices_of(T), ind.value_or(Indices{}));
            },
            py::arg("T"), py::arg("ind") = py::none(),
            "The image under z_i = sum_k x_k (x' T[i][k] x); ind[i] lists the k of output i")
        .def("linear_combination",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("S"), "The points (1 - t)/2 x + (1 + t)/2 y of this set and S")
        .def("linear_combination",
             py::overload_cast<const Zonotope &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("Z"), "The same for a zonotope")
        .def("linear_combination",
             py::overload_cast<const Interval &>(&PolyZonotope::linear_combination, py::const_),
             py::arg("I"), "The same for a box")
        // the hull and the derivatives
        .def("convex_hull", py::overload_cast<>(&PolyZonotope::convex_hull, py::const_),
             "The segments between two points of the set (CORA's convHull_ with one argument)")
        .def("convex_hull",
             py::overload_cast<const PolyZonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("S"), "A set that contains this set and S")
        .def("convex_hull",
             py::overload_cast<const Zonotope &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("Z"), "The same for a zonotope")
        .def("convex_hull",
             py::overload_cast<const Interval &>(&PolyZonotope::convex_hull, py::const_),
             py::arg("I"), "The same for a box")
        .def("jacobian", &PolyZonotope::jacobian, py::arg("id") = py::none(),
             "The derivative of the dependent part along each factor id")
        .def("outer_approx", &PolyZonotope::outer_approx, py::arg("tol"), py::arg("id"),
             "The set with the dependent generators below tol boxed")
        // the grouping by exponents
        .def("part_zonotope", &PolyZonotope::part_zonotope, py::arg("id"),
             "A set that holds the set, its generators grouped by the exponents of the factors id")
        // the canonical form
        .def(
            "compact",
            [](const PolyZonotope &P, const std::optional<std::string> &method, Tol) {
                if (method && *method != "all")
                    CORA_FAIL(Error::no_specific_alg, "compact: a polynomial zonotope has the "
                                                      "method 'all' only, got '" +
                                                          *method + "'");
                return P.compact();
            },
            py::arg("method") = py::none(), py::arg("tol") = py::none(),
            "The set without zero generators and unused factors (method 'all')")
        // the identifiers and the factors
        .def(
            "get_subset",
            [](const PolyZonotope &P, const std::vector<int64_t> &ids, const py::object &val) {
                if (py::isinstance<Interval>(val))
                    return P.get_subset(ids, py::cast<Interval>(val));
                return P.get_subset(ids, tensor_of(val, "val"));
            },
            py::arg("id"), py::arg("val"),
            "The subset for the factors id at the values val (a vector) or in the boxes val")
        .def(
            "replace_id",
            [](const PolyZonotope &P, const std::vector<int64_t> &old_ids,
               const std::optional<std::vector<int64_t>> &new_ids) {
                return new_ids ? P.replace_id(old_ids, *new_ids) : P.replace_id(old_ids);
            },
            py::arg("id_old"), py::arg("id_new") = py::none(),
            "Renames the identifiers id_old to id_new; with one argument all identifiers become it")
        // adding and removing factors
        .def("restore_id", &PolyZonotope::restore_id, py::arg("id"),
             "Adds the identifiers the set lacks, as unused factors")
        .def("rm_id", &PolyZonotope::rm_id, py::arg("id"),
             "Removes the factors id: they are fixed to 1")
        .def("only_id", &PolyZonotope::only_id, py::arg("id"),
             "The part that depends on the factors id alone and the remainder")
        // the independent part, the empty set and the comparison
        .def("no_indep", &PolyZonotope::no_indep, "The set without its independent generators")
        .def_static("empty", &PolyZonotope::empty, py::arg("n") = 0,
                    "Not supported: a polynomial zonotope has no empty member")
        .def(
            "isequal",
            [](const PolyZonotope &P, const py::object &S, Tol tol) {
                // a zonotope or a box is compared as a polynomial zonotope
                if (py::isinstance<Zonotope>(S)) return P.isequal(py::cast<Zonotope>(S), tol);
                if (py::isinstance<Interval>(S)) return P.isequal(py::cast<Interval>(S), tol);
                return P.isequal(py::cast<PolyZonotope>(S), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(),
            "Whether the set equals a polynomial zonotope, a zonotope or a box up to tol")
        // sums, stacks and substitutions
        .def(
            "sum",
            [](const PolyZonotope &P, const std::vector<PolyZonotope> &list) {
                return P.sum(list);
            },
            py::arg("list"), "The sum with polynomial zonotopes over shared factors")
        .def_static("stack", &PolyZonotope::stack, py::arg("sets"),
                    "The polynomial zonotopes one below the other, shared factors staying shared")
        // the factors fixed to values or replaced by polynomials
        .def(
            "resolve",
            [](const PolyZonotope &P, const py::object &x,
               const std::optional<std::vector<int64_t>> &ids) {
                return P.resolve(tensor_of(x, "x"), ids);
            },
            py::arg("x"), py::arg("id") = py::none(),
            "The set with the factors id set to the values x")
        .def("subs", &PolyZonotope::subs, py::arg("pZin"), py::arg("id") = py::none(),
             "The factors id replaced by the coordinates of pZin")
        // restructuring and the type test
        .def("restructure", &PolyZonotope::restructure,
             "A set without independent generators that holds the set")
        .def("representsa", &PolyZonotope::representsa, py::arg("type"),
             py::arg("tol") = py::none(), "Whether the set is also a set of the CORA type")
        // the halves along a dependent factor
        .def("split_dep_factor", &PolyZonotope::split_dep_factor, py::arg("id"),
             "The halves along the factor with the identifier id: alpha becomes (alpha +- 1) / 2")
        .def("split_longest_gen", &PolyZonotope::split_longest_gen,
             "The halves along the factor of the longest dependent generator")
        // CORA's approximate test: False is certain
        .def(
            "is_intersecting",
            [](const PolyZonotope &P, const Polytope &S, const std::string &method, Tol tol) {
                return P.is_intersecting(S, method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "False if the set certainly misses the polytope, else True");
    m.attr("PolyZonotope").attr("__array_ufunc__") = py::none();
}

/// The error of * with a matrix or a set: * scales by a number, @ maps.
[[noreturn]] void aux_star_refused(const char *name) {
    CORA_FAIL(Error::noops, std::string("cora: * multiplies a ") + name +
                                " by a number only; use M @ S (or S @ M) for a linear map");
}

/// The products of a set class: M @ S maps (map(S, M)), S @ M maps the points x to x M (M' x),
/// and * scales by a number from either side; * with an array or a set is refused, naming @. A
/// 1-D array v is the row (1, n) from either side, as NumPy's v @ x and x @ v.
template <class T, class Map, class Scale>
void bind_products(const py::object &cls, const char *name, Map map, Scale scale) {
    const auto set = [&cls](const char *op, auto f) {
        cls.attr(op) = py::cpp_function(f, py::is_method(cls));
    };
    set("__rmatmul__", [map](const T &A, const py::object &o) -> py::object {
        if (const std::optional<Tensor> M = as_tensor(o))
            return map(A, M->ndim() == 1 ? M->expand_dims(-2) : *M);
        return not_implemented();
    });
    set("__matmul__", [map](const T &A, const py::object &o) -> py::object {
        if (const std::optional<Tensor> M = as_tensor(o))
            return map(A, M->ndim() == 1 ? M->expand_dims(-2) : M->matrix_transpose());
        return not_implemented();
    });
    // a number from either side; an array or a set is a mistake for @
    const auto product = [scale, name](const T &A, const py::object &o) -> py::object {
        if (is_number(o)) return scale(A, py::cast<double>(o));
        if (as_tensor(o) || py::isinstance<ContSet>(o)) aux_star_refused(name);
        return not_implemented();
    };
    set("__mul__", product);
    set("__rmul__", product);
}

/// A set scaled by a number in its own class (ContSet::times).
template <class T>
py::object aux_scaled(const T &A, double s) {
    return object_of(static_cast<const ContSet &>(A).times(s));
}

/// The shift o of a set of dimension n as a point (..., n): an array as it is, a number on every
/// coordinate (NumPy's broadcast); nothing for anything else.
std::optional<Tensor> aux_shift_of(const py::object &o, int64_t n, const char *what) {
    if (is_number(o))
        return Tensor::from_data(
            std::vector<double>(static_cast<std::size_t>(n), py::cast<double>(o)), Shape{n});
    if (as_tensor(o)) return point_of(o, what);
    return std::nullopt;
}

void bind_operators(py::module_ &m) {
    const py::object Z = m.attr("Zonotope"), I = m.attr("Interval"), E = m.attr("EmptySet"),
                     F = m.attr("Fullspace");
    const py::object CZ = m.attr("ConZonotope");
    CZ.attr("__array_ufunc__") = py::none(); // numpy defers to its operators
    m.attr("Polytope").attr("__array_ufunc__") = py::none();
    m.attr("Ellipsoid").attr("__array_ufunc__") = py::none();
    m.attr("Capsule").attr("__array_ufunc__") = py::none();
    Z.attr("__array_ufunc__") = py::none(); // numpy defers to the operators below
    I.attr("__array_ufunc__") = py::none();
    E.attr("__array_ufunc__") = py::none();
    F.attr("__array_ufunc__") = py::none();
    const auto method = [](const py::object &cls, const char *name, auto f) {
        cls.attr(name) = py::cpp_function(f, py::is_method(cls));
    };

    // Polytope: a point shifts it, a set adds, a matrix maps it
    const py::object P = m.attr("Polytope");
    const auto polytope_sum = [](const Polytope &A, const py::object &o) -> py::object {
        if (py::isinstance<Polytope>(o)) return py::cast(A.plus(py::cast<Polytope>(o)));
        if (py::isinstance<Interval>(o)) return py::cast(A.plus(py::cast<Interval>(o)));
        // a point (..., n) as it is, a number on every coordinate
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A.plus(*v));
        return not_implemented();
    };
    // the sum is commutative; the difference only shifts
    method(P, "__add__", polytope_sum);
    method(P, "__radd__", polytope_sum);
    method(P, "__sub__", [](const Polytope &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A.minus(*v));
        return not_implemented();
    });
    // a matrix maps the set, a number scales it
    bind_products<Polytope>(
        P, "Polytope", [](const Polytope &A, const Tensor &M) { return py::cast(M * A); },
        aux_scaled<Polytope>);

    // Polygon: a point shifts it, a polygon adds, a matrix maps it
    const py::object PG = m.attr("Polygon");
    PG.attr("__array_ufunc__") = py::none();
    const auto polygon_sum = [](const Polygon &A, const py::object &o) -> py::object {
        if (py::isinstance<Polygon>(o)) return py::cast(A.plus(py::cast<Polygon>(o)));
        if (const auto v = aux_shift_of(o, 2, "the point")) return py::cast(A.plus(*v));
        return not_implemented();
    };
    method(PG, "__add__", polygon_sum);
    method(PG, "__radd__", polygon_sum);
    method(PG, "__sub__", [](const Polygon &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, 2, "the point")) return object_of(A.minus(*v));
        return not_implemented();
    });
    bind_products<Polygon>(
        PG, "Polygon", [](const Polygon &A, const Tensor &M) { return object_of(A.linear_map(M)); },
        aux_scaled<Polygon>);

    // ConZonotope: a point shifts it, a matrix or number maps it
    const auto con_zonotope_sum = [](const ConZonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A + *v);
        return not_implemented();
    };
    method(CZ, "__add__", con_zonotope_sum);
    method(CZ, "__radd__", con_zonotope_sum);
    method(CZ, "__sub__", [](const ConZonotope &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A - *v);
        return not_implemented();
    });
    bind_products<ConZonotope>(
        CZ, "ConZonotope", [](const ConZonotope &A, const Tensor &M) { return py::cast(M * A); },
        [](const ConZonotope &A, double s) {
            return py::cast(ConZonotope(A.c() * s, A.generators() * s, A.A(), A.b()));
        });

    // ZonoBundle: a point shifts it, a set adds to it, a matrix or number maps it
    const py::object ZB = m.attr("ZonoBundle");
    ZB.attr("__array_ufunc__") = py::none();
    const auto bundle_sum = [](const ZonoBundle &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A.plus(*v));
        return not_implemented();
    };
    method(ZB, "__add__", bundle_sum);
    method(ZB, "__radd__", bundle_sum);
    bind_products<ZonoBundle>(
        ZB, "ZonoBundle",
        [](const ZonoBundle &A, const Tensor &M) { return py::cast(A.linear_map(M)); },
        [](const ZonoBundle &A, double s) {
            return py::cast(A.linear_map(A.zonotopes().front().center().eye_like(A.dim()) * s));
        });

    // Zonotope
    const auto zonotope_sum = [](const Zonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A + *v);
        return not_implemented();
    };
    method(Z, "__add__", zonotope_sum);
    method(Z, "__radd__", zonotope_sum);
    method(Z, "__sub__", [](const Zonotope &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A - *v);
        return not_implemented();
    });
    method(Z, "__neg__", [](const Zonotope &A) { return -A; });
    // M @ Z maps, Z @ M is the points times M (matmul_right), a number scales
    bind_products<Zonotope>(
        Z, "Zonotope", [](const Zonotope &A, const Tensor &M) { return py::cast(M * A); },
        [](const Zonotope &A, double s) { return py::cast(s * A); });
    // a matrix zonotope times a matrix zonotope, a zonotope or a matrix
    method(Z, "__matmul__", [](const Zonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<Zonotope>(o)) return py::cast(A.matmul(py::cast<Zonotope>(o)));
        // a 1-D array is the column vector of the product
        if (const std::optional<Tensor> M = as_tensor(o))
            return py::cast(A.matmul_right(M->ndim() == 1 ? M->expand_dims(-1) : *M));
        return not_implemented();
    });
    method(Z, "__pow__", [](const Zonotope &A, int64_t k) { return mat_exp::matrix_power(A, k); });

    // Interval: an array is a point (..., n) or a matrix (..., r, c) as it is, not a column
    const auto array_of = [](const py::object &o) -> std::optional<Tensor> {
        if (!as_tensor(o)) return std::nullopt;
        return point_of(o, "the operand");
    };
    const auto interval_sum = [array_of](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (is_number(o)) return py::cast(A + py::cast<double>(o));
        if (const std::optional<Tensor> v = array_of(o)) return py::cast(A + *v);
        return not_implemented();
    };
    method(I, "__add__", interval_sum);
    method(I, "__radd__", interval_sum);
    // an interval, a number or a matrix subtracted
    method(I, "__sub__", [array_of](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) return py::cast(A - py::cast<Interval>(o));
        if (is_number(o)) return py::cast(A + -py::cast<double>(o));
        if (const std::optional<Tensor> v = array_of(o)) return py::cast(A - *v);
        return not_implemented();
    });
    method(I, "__rsub__", [array_of](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o)) return py::cast(-A + py::cast<double>(o));
        if (const std::optional<Tensor> v = array_of(o)) return py::cast(*v - A);
        return not_implemented();
    });
    method(I, "__truediv__", [](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o)) return py::cast(A / py::cast<double>(o));
        return not_implemented();
    });
    // a number or a matrix divided by an interval
    method(I, "__rtruediv__", [](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o) || as_tensor(o))
            return py::cast(Interval::rdivide(operand(A, o, "the numerator"), A));
        return not_implemented();
    });
    method(I, "__pow__", [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) return py::cast(A.power(py::cast<Interval>(o)));
        if (is_number(o)) return py::cast(A.power(py::cast<double>(o)));
        if (as_tensor(o)) return py::cast(A.power(point_of(o, "the exponent")));
        return not_implemented();
    });
    method(I, "__rpow__", [](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o) || as_tensor(o))
            return py::cast(Interval::power(operand(A, o, "the base"), A));
        return not_implemented();
    });
    method(I, "__le__", [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) return py::cast(A <= py::cast<Interval>(o));
        return not_implemented();
    });
    // comparison with another interval
    method(I, "__lt__", [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) return py::cast(A < py::cast<Interval>(o));
        return not_implemented();
    });
    method(I, "__neg__", [](const Interval &A) { return -A; });
    method(I, "__pos__", [](const Interval &A) { return +A; });
    // an interval matrix times a matrix, an interval matrix or a set (the interval product)
    bind_products<Interval>(
        I, "Interval", [](const Interval &A, const Tensor &M) { return py::cast(M * A); },
        [](const Interval &A, double s) { return py::cast(s * A); });
    const auto interval_map = [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Zonotope>(o)) return py::cast(A * py::cast<Zonotope>(o));
        // the products of an interval matrix
        if (py::isinstance<Interval>(o)) return py::cast(A.matmul(py::cast<Interval>(o)));
        if (py::isinstance<EmptySet>(o)) return py::cast(py::cast<EmptySet>(o).linear_map(A));
        // a 1-D array is the column vector of the product
        if (const std::optional<Tensor> M = as_tensor(o))
            return py::cast(A.matmul(M->ndim() == 1 ? M->expand_dims(-1) : *M));
        return not_implemented();
    };
    method(I, "__matmul__", interval_map);

    // Capsule and Ellipsoid: a vector or a set adds
    const auto capsule_sum = [](const Capsule &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A.plus(*v));
        return not_implemented();
    };
    method(m.attr("Capsule"), "__add__", capsule_sum);
    method(m.attr("Capsule"), "__radd__", capsule_sum);
    const auto ellipsoid_sum = [](const Ellipsoid &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        // a vector (..., n) as it is, a number on every coordinate
        if (const auto v = aux_shift_of(o, A.dim(), "the vector")) return py::cast(A.plus(*v));
        return not_implemented();
    };
    method(m.attr("Ellipsoid"), "__add__", ellipsoid_sum);
    method(m.attr("Ellipsoid"), "__radd__", ellipsoid_sum);
    // a matrix maps an ellipsoid or a capsule, a number scales it
    bind_products<Ellipsoid>(
        m.attr("Ellipsoid"), "Ellipsoid",
        [](const Ellipsoid &A, const Tensor &M) { return py::cast(A.linear_map(M)); },
        aux_scaled<Ellipsoid>);
    bind_products<Capsule>(
        m.attr("Capsule"), "Capsule",
        [](const Capsule &A, const Tensor &M) { return py::cast(M * A); }, aux_scaled<Capsule>);
    // EmptySet
    bind_products<EmptySet>(
        E, "EmptySet", [](const EmptySet &A, const Tensor &M) { return py::cast(M * A); },
        [](const EmptySet &A, double s) { return py::cast(s * A); });
    // Fullspace: a point shifts it, a number or matrix maps it
    const auto fullspace_sum = [](const Fullspace &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (as_tensor(o)) return object_of(A.plus(operand_set(o).get()));
        return not_implemented();
    };
    method(F, "__add__", fullspace_sum);
    method(F, "__radd__", fullspace_sum);
    // PolyZonotope: a point or a number shifts it, a set adds, a matrix maps it, a number scales it
    const auto poly_zonotope_sum = [](const PolyZonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) return object_of(plus(A, set_of(o)));
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) return py::cast(A.plus(*v));
        return not_implemented();
    };
    method(m.attr("PolyZonotope"), "__add__", poly_zonotope_sum);
    method(m.attr("PolyZonotope"), "__radd__", poly_zonotope_sum);
    bind_products<PolyZonotope>(
        m.attr("PolyZonotope"), "PolyZonotope",
        [](const PolyZonotope &A, const Tensor &M) { return py::cast(A.linear_map(M)); },
        aux_scaled<PolyZonotope>);
    bind_products<Fullspace>(
        F, "Fullspace", [](const Fullspace &A, const Tensor &M) { return object_of(M * A); },
        [](const Fullspace &A, double s) {
            return object_of(A.linear_map(Tensor::from_data({s}, {1, 1})));
        });

    // S - v shifts by -v and v - S is -S + v, on every class of vectors (a point or a number)
    for (const char *name : {"Zonotope", "Polytope", "ConZonotope", "ZonoBundle", "Capsule",
                             "Ellipsoid", "PolyZonotope"}) {
        const py::object cls = m.attr(name);
        method(cls, "__rsub__", [](const ContSet &A, const py::object &o) -> py::object {
            if (!aux_shift_of(o, A.dim(), "the point")) return not_implemented();
            return object_of(A.uminus()).attr("__add__")(o);
        });
        // the classes with a shift of their own keep it
        if (!py::hasattr(cls, "__sub__"))
            method(cls, "__sub__", [](const ContSet &A, const py::object &o) -> py::object {
                if (const auto v = aux_shift_of(o, A.dim(), "the point"))
                    return object_of(A.minus(*v));
                return not_implemented();
            });
    }
}

// ConPolyZono -------------------------------------------------------------------------------------

/// The exponents as CORA's matrix (p, cols): one column per generator or monomial.
py::array_t<int64_t> exponents_to_python(const Exponents &E, int64_t p) {
    const auto cols = int64_t(E.size());
    py::array_t<int64_t> out({p, cols});
    auto view = out.mutable_unchecked<2>();
    for (int64_t i = 0; i < p; ++i)
        for (int64_t j = 0; j < cols; ++j) view(i, j) = E[std::size_t(j)][std::size_t(i)];
    return out;
}

/// The exponents of Python for `cols` columns of p entries: none is no column (p entries each).
Exponents exponents_or_none(const py::object &E, std::size_t cols, std::size_t p) {
    if (E.is_none() && cols == 0) return {};
    Exponents out = exponents_from_python(E, cols);
    // every column has an entry per factor
    for (const std::vector<int> &col : out)
        if (col.size() != p)
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "ConPolyZono: every exponent column needs one entry per factor");
    return out;
}

void bind_con_poly_zono(py::module_ &m) {
    // the constraint object, its fields and its operations
    py::class_<PolyLevelSet>(m, "PolyLevelSet",
                             "Polynomial equality constraints A mu_R(x) = b on [-1, 1]^p "
                             "(CORALean's PolyLevelSet, the constraint of a ConPolyZono)")
        .def(py::init([](const py::object &A, const py::object &b, const py::object &R, int64_t p) {
                 const Tensor coeff = tensor_of(A, "A");
                 return PolyLevelSet(
                     coeff, point_of(b, "b"),
                     exponents_or_none(R, std::size_t(coeff.shape()[1]), std::size_t(p)), p);
             }),
             py::arg("A"), py::arg("b"), py::arg("R"), py::arg("p"),
             "A (m, q), b (m), the exponents R (p, q) of the monomials, on p factors")
        // the stored rows
        .def_property_readonly(
            "A", [](const PolyLevelSet &P) { return matrix(P.A()); }, "The coefficients (m, q)")
        .def_property_readonly(
            "b", [](const PolyLevelSet &P) { return matrix(P.b()); }, "The right-hand side (m)")
        // the exponents as CORA's matrix
        .def_property_readonly(
            "R",
            [](const PolyLevelSet &P) { return exponents_to_python(P.exponents(), P.num_vars()); },
            "The exponents (p, q) of the monomials")
        // the counts
        .def_property_readonly("num_rows", &PolyLevelSet::num_rows, "The rows m")
        .def_property_readonly("num_vars", &PolyLevelSet::num_vars, "The factors p")
        .def("lhs", &PolyLevelSet::lhs, py::arg("ids"),
             "A mu_R(x) - b as a polynomial zonotope of the rows over the factors ids")
        .def("level_set", &PolyLevelSet::level_set, "The rows as a level set of the factors")
        .def(
            "contains",
            [](const PolyLevelSet &P, const py::object &x, Tol tol) {
                return P.contains(tensor_of(x, "the points"), tol);
            },
            py::arg("x"), py::arg("tol") = py::none(),
            "Whether the points x (N, p) are in the box and meet every row within tol")
        // the operations on the rows
        .def("cart_prod", &PolyLevelSet::cart_prod, py::arg("P"),
             "Both systems, each on its own block of factors")
        .def("compact", &PolyLevelSet::compact, "The monomials of equal exponents merged")
        .def("get_subset", &PolyLevelSet::get_subset, py::arg("k"), py::arg("cen"), py::arg("rad"),
             "The rows at x_k = cen + rad x_k");

    // the set, its fields, its conversions and its operations
    py::class_<ConPolyZono, ContSet>(
        m, "ConPolyZono",
        "The constrained polynomial zonotope: a polynomial zonotope whose dependent factors meet "
        "polynomial equality constraints A mu(a) = b.")
        .def(py::init<const Zonotope &>(), py::arg("Z"), "A zonotope: its generators dependent")
        .def(py::init<const PolyZonotope &>(), py::arg("pZ"), "A polynomial zonotope")
        .def(py::init<const ConZonotope &>(), py::arg("cz"), "A constrained zonotope")
        .def(py::init<const Interval &>(), py::arg("I"), "A box, a generator per side")
        .def(py::init<PolyZonotope, PolyLevelSet>(), py::arg("pZ"), py::arg("cons"),
             "The polynomial zonotope pZ constrained by cons")
        .def(py::init([](const py::object &c, const py::object &G, const py::object &E,
                         const py::object &A, const py::object &b, const py::object &EC,
                         const py::object &GI, const py::object &id) {
                 const Tensor center = point_of(c, "the center");
                 const Tensor dependent = generators_from_python(G, center, "G");
                 const auto h = std::size_t(dependent.shape()[0]);
                 Exponents exps = exponents_from_python(E, h);
                 // the identifiers 1..p unless they are given
                 std::vector<int64_t> ids;
                 if (id.is_none()) {
                     const std::size_t p = exps.empty() ? 0 : exps.front().size();
                     for (std::size_t i = 0; i < p; ++i) ids.push_back(int64_t(i) + 1);
                 } else {
                     ids = py::cast<std::vector<int64_t>>(id);
                 }
                 // the rows: none without A
                 const Tensor coeff = A.is_none() ? center.zeros_like({0, 0}) : tensor_of(A, "A");
                 const Tensor rhs = b.is_none() ? center.zeros_like({0}) : point_of(b, "b");
                 Exponents cexps = exponents_or_none(EC, std::size_t(coeff.shape()[1]), ids.size());
                 return ConPolyZono(center, dependent, std::move(exps), coeff, rhs,
                                    std::move(cexps), generators_from_python(GI, center, "GI"),
                                    ids);
             }),
             py::arg("c"), py::arg("G") = py::none(), py::arg("E") = py::none(),
             py::arg("A") = py::none(), py::arg("b") = py::none(), py::arg("EC") = py::none(),
             py::arg("GI") = py::none(), py::arg("id") = py::none(),
             "center c (n), dependent generators G (h, n), exponents E (p, h; default the "
             "identity), constraints A (m, q) mu_EC(a) = b (m) with EC (p, q), independent "
             "generators GI (r, n) and identifiers id (p; default 1..p)")
        // CORA's fields
        .def_property_readonly(
            "c", [](const ConPolyZono &S) { return matrix(S.c()); }, "The center c (n)")
        .def_property_readonly(
            "G", [](const ConPolyZono &S) { return matrix(S.generators()); },
            "The dependent generators G (h, n), one per row")
        .def_property_readonly(
            "GI", [](const ConPolyZono &S) { return matrix(S.independent_generators()); },
            "The independent generators GI (r, n), one per row")
        .def_property_readonly(
            "E",
            [](const ConPolyZono &S) {
                return exponents_to_python(S.exponents(), int64_t(S.ids().size()));
            },
            "The exponent matrix E (p, h)")
        // the constraint
        .def_property_readonly(
            "A", [](const ConPolyZono &S) { return matrix(S.A()); }, "The constraint rows A (m, q)")
        .def_property_readonly(
            "b", [](const ConPolyZono &S) { return matrix(S.b()); }, "The right-hand side b (m)")
        .def_property_readonly(
            "EC",
            [](const ConPolyZono &S) {
                return exponents_to_python(S.constraint_exponents(), int64_t(S.ids().size()));
            },
            "The exponents EC (p, q) of the constraint's monomials")
        .def_property_readonly(
            "id", [](const ConPolyZono &S) { return S.ids(); }, "The identifiers (p)")
        .def_property_readonly("poly_part", &ConPolyZono::poly_part, "The polynomial zonotope")
        .def_property_readonly("constraints", &ConPolyZono::constraints, "The constraint")
        .def_static("origin", &ConPolyZono::origin, py::arg("n"), "The set {0} of n dimensions")
        .def_static("empty", &ConPolyZono::empty, py::arg("n"), "The empty set of n dimensions")
        // the conversions
        .def("poly_zonotope", &ConPolyZono::poly_zonotope, "The set without its constraint")
        .def("zonotope", &ConPolyZono::zonotope, "A zonotope that holds the set")
        // the maps, the sums and the products
        .def(
            "linear_map",
            [](const ConPolyZono &S, const py::object &M) {
                return S.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), "M * S for a matrix M (k, n)")
        .def(
            "plus",
            [](const ConPolyZono &S, const py::object &T) {
                if (py::isinstance<ConPolyZono>(T)) return S.plus(py::cast<ConPolyZono>(T));
                if (py::isinstance<Zonotope>(T)) return S.plus(py::cast<Zonotope>(T));
                return S.plus(point_of(T, "the point"));
            },
            py::arg("S"), "The Minkowski sum with a ConPolyZono, a zonotope or a point")
        // the sum over shared factors and the products
        .def("exact_plus", &ConPolyZono::exact_plus, py::arg("S"),
             "The sum over the same factors and constraint")
        .def("cart_prod", &ConPolyZono::cart_prod, py::arg("S"), "The Cartesian product")
        .def("intersect", &ConPolyZono::intersect, py::arg("S"), "The intersection (CORA's and)")
        .def("linear_combination", &ConPolyZono::linear_combination, py::arg("S"),
             "The points (1 - t)/2 x + (1 + t)/2 y of this set and S")
        .def("convex_hull", &ConPolyZono::convex_hull, py::arg("S"),
             "A set that holds the convex hull of this set and S")
        .def("dependent", &ConPolyZono::dependent,
             "The independent generators made dependent on new factors")
        // the reductions and the splits
        .def("compact", &ConPolyZono::compact, py::arg("method") = py::none(),
             py::arg("tol") = py::none(), "The set without redundant columns and factors")
        .def("reduce", &ConPolyZono::reduce, py::arg("order") = 1,
             "A set of at most order * dim generators that holds the set (Girard)")
        // the halves
        .def("split", &ConPolyZono::split, py::arg("dim"), py::arg("I") = py::none(),
             "The halves of the box I (default: the set's) along dim, with the set")
        .def("get_subset", &ConPolyZono::get_subset, py::arg("id"), py::arg("val"),
             "The set at the factor id restricted to the box val")
        .def("split_dep_factor", &ConPolyZono::split_dep_factor, py::arg("id"),
             "The halves [-1, 0] and [0, 1] of the factor id")
        .def("split_longest_gen", &ConPolyZono::split_longest_gen,
             "The halves along the factor of the longest generators")
        // the predicates
        .def(
            "isequal",
            [](const ConPolyZono &S, const py::object &T, Tol tol) {
                return S.isequal(py::cast<ConPolyZono>(T), tol);
            },
            py::arg("S"), py::arg("tol") = py::none(), "Whether the stored data agree within tol")
        .def("representsa", &ConPolyZono::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the set is a point or (shown) empty");
}

// Dynamics ----------------------------------------------------------------------------------------

/// The time points of a simulation as one array, the time first: (steps + 1, ..., n, N).
py::object stack_time(const std::vector<Tensor> &points) {
    if (points.empty()) CORA_FAIL(Error::report_to_dev, "cora: a simulation without time points");
#ifdef CORACPP_PYTHON_TORCH
    if (is_torch(points[0])) {
        std::vector<torch::Tensor> all;
        all.reserve(points.size());
        for (const Tensor &x : points) all.push_back(to_torch(x));
        return py::cast(torch::stack(torch::broadcast_tensors(all), 0));
    }
#endif
    py::list all;
    for (const Tensor &x : points) all.append(matrix(x));
    return py::module_::import("numpy").attr("stack")(all);
}

/// The algorithm name kwargs give (popped from it), else `fallback`.
std::string pop_alg(py::dict &kwargs, const std::string &fallback) {
    if (!kwargs.contains("alg")) return fallback;
    const std::string name = py::cast<std::string>(kwargs["alg"]);
    PyDict_DelItemString(kwargs.ptr(), "alg");
    return name;
}

/// The algorithms registered from Python, {(system, operation, name): function}.
py::dict registered_algorithms() { return py::module_::import("cora.extend").attr("ALGORITHMS"); }

/// The names of the algorithms registered from Python for (system, operation).
std::vector<std::string> registered_names(const char *system, const char *operation) {
    std::vector<std::string> names;
    for (const auto &item : registered_algorithms()) {
        const py::tuple key = py::reinterpret_borrow<py::tuple>(item.first);
        if (py::cast<std::string>(key[0]) == system && py::cast<std::string>(key[1]) == operation)
            names.push_back(py::cast<std::string>(key[2]));
    }
    return names;
}

/// The keyword `key` of an operation, which must be given.
py::object required(const py::kwargs &kwargs, const char *key, const char *operation) {
    if (!kwargs.contains(key))
        CORA_FAIL(Error::wrong_value,
                  std::string(operation) + ": the keyword '" + key + "' is missing");
    return kwargs[key];
}

/// An operation run from keyword arguments: the problem P and an algorithm of the variant V,
/// built in or registered from Python; `extra` names keywords the caller takes itself. One
/// positional argument is the first field of P (the initial set or state).
template <class P, class V, class Run>
py::object run_with_kwargs(const py::object &self, const char *operation, const py::args &args,
                           const py::kwargs &kwargs, const std::vector<std::string> &extra, Run run,
                           const std::function<void(const P &)> &validate = {}) {
    const std::string system_name = py::str(py::type::of(self).attr("__name__"));
    const char *system = system_name.c_str();
    py::dict rest; // a copy: the keys used are removed
    for (const auto &item : kwargs) rest[item.first] = item.second;
    const char *first = std::get<0>(P::fields()).name;
    if (args.size() > 1 || (args.size() == 1 && kwargs.contains(first)))
        CORA_FAIL(Error::wrong_value, std::string(operation) + ": give " + first +
                                          " as the one positional argument, the rest by keyword");
    if (args.size() == 1) rest[first] = args[0];
    for (const std::string &k : extra)
        if (rest.contains(k.c_str())) PyDict_DelItemString(rest.ptr(), k.c_str());
    const std::vector<std::string> builtin = algorithm_names<V>();
    const std::string name = pop_alg(rest, builtin.front());
    const P problem = fill(P{}, rest);
    const std::string where = operation;
    if (std::optional<V> alg = algorithm<V>(name, rest)) {
        // the problem, this algorithm's options and the caller's keywords are known
        std::vector<std::string> known = field_names<P>();
        std::visit(
            [&](const auto &a) {
                for (const std::string &f : field_names<std::decay_t<decltype(a)>>())
                    known.push_back(f);
            },
            *alg);
        for (const std::string &k : extra) known.push_back(k);
        known.emplace_back("alg");
        const std::vector<std::string> others =
            algorithm_fields<V>(std::make_index_sequence<std::variant_size_v<V>>());
        refuse_leftovers(rest, known, where, others, name);
        return run(problem, *alg);
    }
    // an algorithm of Python: the same problem checks, then the function with the other keywords
    const py::dict algorithms = registered_algorithms();
    const py::tuple key = py::make_tuple(system, operation, name);
    if (!algorithms.contains(key) || !validate) {
        std::vector<std::string> names = builtin;
        for (const std::string &r : registered_names(system, operation)) names.push_back(r);
        CORA_FAIL(Error::wrong_value, unknown_algorithm(name, names, where));
    }
    validate(problem);
    return algorithms[key](self, py::cast(problem), **rest);
}

void bind_problems(py::module_ &m) {
    // the reachable sets, with the times of an adaptive step size
    py::class_<ReachSet>(m, "ReachSet", "The reachable sets: lists of zonotopes.")
        .def(py::init([](std::vector<Zonotope> time_interval, std::vector<Zonotope> time_point,
                         double time_step, std::vector<double> time) {
                 // the reachable sets and their step
                 return ReachSet{std::move(time_interval), std::move(time_point), time_step,
                                 std::move(time)};
             }),
             py::arg("time_interval") = std::vector<Zonotope>(),
             py::arg("time_point") = std::vector<Zonotope>(), py::arg("time_step") = 0.0,
             py::arg("time") = std::vector<double>())
        .def_readonly("time_step", &ReachSet::time_step, "the step between the sets; 0 if unknown")
        .def_readonly("time", &ReachSet::time,
                      "the step times t_0, ..., t_K of an adaptive step size; empty otherwise")
        // the sets over the steps and at their ends
        .def_readonly("time_interval", &ReachSet::time_interval,
                      "time_interval[k] over [k*time_step, (k+1)*time_step]")
        .def_readonly("time_point", &ReachSet::time_point, "time_point[k] at k*time_step");

    py::class_<ReachProblem>(m, "ReachProblem", "What reach and verify are asked (CORA's params).")
        .def_readonly("initial_set", &ReachProblem::initial_set, "The initial set X0")
        .def_readonly("input_set", &ReachProblem::input_set, "The input set U, or None")
        .def_readonly("t_final", &ReachProblem::t_final, "The final time");

    py::class_<Falsification>(m, "Falsification", "A trajectory that violates a specification.")
        .def_property_readonly(
            "x0", [](const Falsification &f) { return values(f.x0.squeeze(-1)); },
            "the state at time 0")
        .def_readonly("time", &Falsification::time, "the time it is violated");

    py::class_<VerifyResult>(m, "VerifyResult", "The outcome of verify.")
        .def_readonly("verified", &VerifyResult::verified,
                      "True if the specification holds on the whole horizon")
        .def_readonly("computation_time", &VerifyResult::computation_time, "seconds spent")
        // the fields of the verification result
        .def_readonly("iterations", &VerifyResult::iterations, "passes of the adaptive loop")
        .def_readonly("time_step", &VerifyResult::time_step, "step size of the last pass")
        .def_readonly("num_steps", &VerifyResult::num_steps, "number of steps of the last pass")
        .def_readonly("falsification", &VerifyResult::falsification, "a Falsification, or None");
}

/// The algorithm of the variant named `name`, filled from kwargs; refuses what is left over.
template <class Variant>
Variant step_algorithm(const std::string &name, py::dict kwargs, const std::string &where) {
    const std::optional<Variant> a = algorithm<Variant>(name, kwargs);
    if (!a)
        CORA_FAIL(Error::wrong_value, unknown_algorithm(name, algorithm_names<Variant>(), where));
    std::vector<std::string> known;
    std::visit([&](const auto &alg) { known = field_names<std::decay_t<decltype(alg)>>(); }, *a);
    const std::vector<std::string> others =
        algorithm_fields<Variant>(std::make_index_sequence<std::variant_size_v<Variant>>());
    refuse_leftovers(kwargs, known, where, others, name);
    return *a;
}

/// The linear reach algorithm named `name`, filled from kwargs.
alg::LinearReach linear_reach_algorithm(const std::string &name, py::dict kwargs,
                                        const std::string &where) {
    return step_algorithm<alg::LinearReach>(name, std::move(kwargs), where);
}

/// The result structs of the steps of a linear system, with their sets as properties.
py::class_<CanonicalForm> bind_linear_steps(py::module_ &m) {
    // its system is added once LinearSys is bound
    py::class_<CanonicalForm> canonical(m, "CanonicalForm",
                                        "A system in canonical form with its input.");
    canonical.def_readonly("U", &CanonicalForm::U, "The centered input set in the state space")
        .def_property_readonly(
            "u", [](const CanonicalForm &c) { return matrix(c.u); },
            "The constant input per step (n, steps)");
    py::class_<HomogeneousSolution>(m, "HomogeneousSolution", "The homogeneous solution of a step.")
        .def_readonly("time_point", &HomogeneousSolution::time_point, "The set at the end")
        .def_readonly("time_interval", &HomogeneousSolution::time_interval, "The set over the step")
        .def_readonly("state_curvature", &HomogeneousSolution::state_curvature, "F X");
    // the solutions of a step
    py::class_<ConstantSolution>(m, "ConstantSolution", "The solution of a constant input.")
        .def_readonly("time_point", &ConstantSolution::time_point, "The set at the end")
        .def_readonly("input_curvature", &ConstantSolution::input_curvature, "G u")
        .def_readonly("time_interval", &ConstantSolution::time_interval, "The set over the step");
    // a step with a constant input
    py::class_<AffineSolution>(m, "AffineSolution", "The solution of a step with a constant input.")
        .def_readonly("time_point", &AffineSolution::time_point, "The set at the end")
        .def_readonly("constant", &AffineSolution::constant, "The part of the constant input")
        .def_readonly("time_interval", &AffineSolution::time_interval, "The set over the step")
        .def_readonly("state_curvature", &AffineSolution::state_curvature, "F X")
        .def_readonly("input_curvature", &AffineSolution::input_curvature, "G u");
    // one step of reach, and what it hands on
    py::class_<OneStep>(m, "OneStep", "One step of reach with the sets it is made of.")
        .def_readonly("time_point", &OneStep::time_point, "The reachable set at the end")
        .def_readonly("time_interval", &OneStep::time_interval, "The reachable set over the step")
        // the parts the sets of the step are made of
        .def_readonly("homogeneous_time_point", &OneStep::homogeneous_time_point,
                      "The homogeneous solution at the end plus the constant input")
        .def_readonly("homogeneous_time_interval", &OneStep::homogeneous_time_interval,
                      "The enclosure of the step without the time-varying input")
        // the input solutions and the curvatures
        .def_readonly("time_varying", &OneStep::time_varying, "The time-varying input solution")
        .def_readonly("constant", &OneStep::constant, "The constant input solution")
        .def_readonly("state_curvature", &OneStep::state_curvature, "F X")
        .def_readonly("input_curvature", &OneStep::input_curvature, "G u");
    // the error of a linearized trajectory
    py::class_<TrajectoryError>(m, "TrajectoryError", "The error of a linearized trajectory.")
        .def_readonly("error", &TrajectoryError::error, "The set that encloses the error")
        .def_readonly("c_tilde", &TrajectoryError::c_tilde,
                      "The box of the coefficients A_tilde' n")
        .def_readonly("d_tilde", &TrajectoryError::d_tilde, "The box of the offset -n' u_tilde");
    // what a step hands on to the next
    py::class_<ReachState>(m, "ReachState", "What a step of init_reach and post hands on.")
        .def_readonly("homogeneous", &ReachState::homogeneous, "The homogeneous set over the step")
        .def_readonly("homogeneous_time_point", &ReachState::homogeneous_time_point,
                      "The homogeneous set at the end")
        .def_readonly("aux", &ReachState::aux, "The input solution of the first step, mapped on")
        .def_readonly("par", &ReachState::par, "The sum of the input solutions so far")
        .def_readonly("trans", &ReachState::trans, "The constant part of the input");
    // one step of init_reach or post
    py::class_<ReachStep>(m, "ReachStep", "One step of init_reach or post.")
        .def_readonly("time_interval", &ReachStep::time_interval, "The reachable set over the step")
        .def_readonly("time_point", &ReachStep::time_point, "The reachable set at the end")
        .def_readonly("state", &ReachStep::state, "The state for the next step");
    return canonical;
}

void bind_linear_sys(py::module_ &m) {
    // the results of the steps first, then the system
    py::class_<CanonicalForm> canonical = bind_linear_steps(m);
    py::class_<LinearSys>(m, "LinearSys", "The linear system x' = A x + B u, y = C x.")
        .def(py::init([](const Array &A, const py::object &B, const py::object &C,
                         bool custom_backward) {
                 // custom_backward: hand-written backward pass of the matrix exponential (torch)
                 const auto t = [&](const py::object &o, const char *what) {
#ifdef CORACPP_PYTHON_TORCH
                     if (custom_backward) return from_torch(py::cast<torch::Tensor>(o), true);
#endif
                     if (custom_backward)
                         CORA_FAIL(Error::install, "custom_backward needs the torch build");
                     return matrix_of(o, what);
                 };
                 if (B.is_none()) return LinearSys(t(A, "A"));
                 // the output matrix is optional
                 return LinearSys(t(A, "A"), t(B, "B"),
                                  C.is_none() ? std::nullopt : std::optional<Tensor>(t(C, "C")));
             }),
             py::arg("A"), py::arg("B") = py::none(), py::arg("C") = py::none(),
             py::arg("custom_backward") = false,
             "x' = A x (+ B u), y = C x: A (..., n, n), B (n, m), C (p, n); without C the output "
             "is x")
        .def_property_readonly(
            "A", [](const LinearSys &sys) { return matrix(sys.A()); },
            "The system matrix A (..., n, n)")
        .def_property_readonly(
            "B",
            [](const LinearSys &sys) -> std::optional<Array> {
                if (!sys.B()) return std::nullopt;
                return matrix(*sys.B());
            },
            "The input matrix B (n, m), or None")
        .def_property_readonly(
            "C",
            [](const LinearSys &sys) -> std::optional<Array> {
                // the output matrix is optional
                if (!sys.C()) return std::nullopt;
                return matrix(*sys.C());
            },
            "The output matrix C (p, n), or None (then the output is x)")
        .def_property_readonly("dim", &LinearSys::dim, "The number of states n")
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                return run_with_kwargs<ReachProblem, alg::LinearReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem &p, const alg::LinearReach &a) {
                        return py::cast(sys.reach(p, a));
                    },
                    [&](const ReachProblem &p) { sys.validate(p); });
            },
            "reach(initial_set=X0, t_final=T, alg='standard', time_step=dt, taylor_terms=10, "
            "zonotope_order=50, input_set=U): the reachable sets; alg 'standard' or "
            "'wrapping_free', or one registered with cora.register_algorithm")
        // output sets of the reachable sets
        .def("output_set", &LinearSys::output_set, py::arg("R"),
             "The output sets y = C x of the reachable sets R")
        .def(
            "simulate",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                return run_with_kwargs<SimulationProblem, alg::LinearSimulate>(
                    self, "simulate", args, kwargs, {},
                    [&](const SimulationProblem &p, const alg::LinearSimulate &a) {
                        return stack_time(sys.simulate(p, a));
                    });
            },
            "simulate(initial_state=x0 (..., N, n), t_final=T, time_step=dt, input=u (N, m) or "
            "(m,)): the states (steps + 1, ..., N, n), time first; exact")
        // random trajectories from points of the sets
        .def(
            "simulate_random",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                const int64_t points =
                    py::cast<int64_t>(required(kwargs, "points", "simulate_random"));
                // random simulation needs the points and the generator
                cora::Rng &rng = py::cast<cora::Rng &>(required(kwargs, "rng", "simulate_random"));
                return run_with_kwargs<RandomSimulationProblem, alg::LinearSimulate>(
                    self, "simulate_random", args, kwargs, {"points", "rng"},
                    [&](const RandomSimulationProblem &p, const alg::LinearSimulate &a) {
                        return stack_time(sys.simulate_random(p, a, points, rng));
                    });
            },
            "simulate_random(initial_set=X0, t_final=T, time_step=dt, points=N, rng=rng, "
            "input_set=U): simulate from N random points of X0 (and constant inputs of U)")
        // the matrices of one step
        .def("correction_matrix_state", &LinearSys::correction_matrix_state, py::arg("time_step"),
             py::arg("taylor_terms"), "The interval matrix F of the curvature enlargement")
        .def("correction_matrix_input", &LinearSys::correction_matrix_input, py::arg("time_step"),
             py::arg("taylor_terms"), "The interval matrix G of the curvature of the input")
        .def("expm_remainder", &LinearSys::expm_remainder, py::arg("time_step"),
             py::arg("taylor_terms"), "The error box of the truncated series of e^{|A| dt}")
        // canonical form, with the constant input per step
        .def(
            "canonical_form",
            [](const LinearSys &sys, const Zonotope &U, const py::object &u_vec) {
                return sys.canonical_form(
                    U, u_vec.is_none() ? std::nullopt
                                       : std::optional<Tensor>(matrix_of(u_vec, "u_vec")));
            },
            py::arg("U"), py::arg("u_vec") = py::none(),
            "The system with B = I, the centered input set and the constant input per step")
        // canonical form
        .def("is_canonical_form", &LinearSys::is_canonical_form,
             "Whether B and C are identity matrices")
        // the solutions of one step
        .def("homogeneous_solution", &LinearSys::homogeneous_solution, py::arg("X"),
             py::arg("time_step"), py::arg("taylor_terms"),
             "The solution of x' = A x over one step: the set at its end, over it and F X")
        // the input solutions: the terms apart, and for a constant input
        .def("particular_solution_time_varying", &LinearSys::particular_solution_time_varying,
             py::arg("U"), py::arg("time_step"), py::arg("taylor_terms"),
             "What the input u(t) in U adds over one step, the terms of A kept apart")
        .def("particular_solution_constant", &LinearSys::particular_solution_constant, py::arg("U"),
             py::arg("time_step"), py::arg("taylor_terms"),
             "What a constant input in U adds over one step, with its curvature")
        // the solution with a constant input u
        .def(
            "affine_solution",
            [](const LinearSys &sys, const Zonotope &X, const py::object &u, double time_step,
               int taylor_terms) {
                return sys.affine_solution(X, point_of(u, "u"), time_step, taylor_terms);
            },
            py::arg("X"), py::arg("u"), py::arg("time_step"), py::arg("taylor_terms"),
            "The solution of one step of x' = A x + u for the constant input u (n,)")
        // a whole step of reach
        .def(
            "one_step",
            [](const LinearSys &sys, const Zonotope &X, const Zonotope &U, const py::object &u,
               double time_step, int taylor_terms) {
                return sys.one_step(X, U, point_of(u, "u"), time_step, taylor_terms);
            },
            py::arg("X"), py::arg("U"), py::arg("u"), py::arg("time_step"), py::arg("taylor_terms"),
            "One step of reach from X with the input set U and the constant input u (n,)")
        // the first step and the steps after it
        .def(
            "init_reach",
            [](const LinearSys &sys, const Zonotope &R_init, const std::optional<Zonotope> &U,
               const py::object &u_trans, const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.init_reach(R_init, U,
                                      u_trans.is_none()
                                          ? std::nullopt
                                          : std::optional<Tensor>(point_of(u_trans, "u_trans")),
                                      linear_reach_algorithm(alg, options, "init_reach"));
            },
            py::arg("R_init"), py::arg("U") = py::none(), py::arg("u_trans") = py::none(),
            py::arg("alg") = "standard",
            "The first step of the algorithm 'standard' or 'wrapping_free' (options as keywords)")
        // the steps after the first
        .def(
            "post",
            [](const LinearSys &sys, const ReachState &state, const std::string &alg,
               const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.post(state, linear_reach_algorithm(alg, options, "post"));
            },
            py::arg("state"), py::arg("alg") = "standard",
            "The step after state, with the algorithm and options of init_reach")
        // the adaptive error of the input solution
        .def(
            "error_solution_adaptive",
            [](const LinearSys &sys, const Zonotope &Vdyn, double time_step, double zeta_tabs,
               const std::optional<Zonotope> &Vstat, const std::optional<int> &taylor_terms) {
                return sys.error_solution_adaptive(Vdyn, Vstat, time_step, zeta_tabs, taylor_terms);
            },
            py::arg("Vdyn"), py::arg("time_step"), py::arg("zeta_tabs"),
            py::arg("Vstat") = py::none(), py::arg("taylor_terms") = py::none(),
            "The error of the input solution over a step, cut where the series gains little")
        // the error of the linearization
        .def(
            "trajectory_error",
            [](const LinearSys &sys, const py::object &f, const py::object &u, const Zonotope &R0,
               double t_min, double t_max, double t_c, int order, const py::object &n) {
                // one flow value, or the values at the start and the end
                std::vector<Tensor> flows;
                if (py::isinstance<py::list>(f) || py::isinstance<py::tuple>(f))
                    for (const py::handle &x : f) flows.push_back(point_of(x, "f"));
                else
                    flows.push_back(point_of(f, "f"));
                return sys.trajectory_error(flows, point_of(u, "u"), R0, t_min, t_max, t_c, order,
                                            point_of(n, "n"));
            },
            py::arg("f"), py::arg("u"), py::arg("R0"), py::arg("t_min"), py::arg("t_max"),
            py::arg("t_c"), py::arg("order"), py::arg("n"),
            "The error of the trajectories against the linearization around t_c, as a set and two "
            "boxes")
        // equality, text and random systems
        .def("isequal", &LinearSys::isequal, py::arg("other"), py::arg("tol") = py::none(),
             "Whether the matrices agree up to tol (default: the repository tolerance)")
        // equal systems have equal matrices
        .def("__eq__",
             [](const LinearSys &a, const py::object &b) -> py::object {
                 if (!py::isinstance<LinearSys>(b)) return not_implemented();
                 return py::cast(a == b.cast<const LinearSys &>());
             })
        .def("__ne__",
             [](const LinearSys &a, const py::object &b) -> py::object {
                 if (!py::isinstance<LinearSys>(b)) return not_implemented();
                 return py::cast(a != b.cast<const LinearSys &>());
             })
        .def("__repr__", &LinearSys::display)
        .def("__str__", &LinearSys::display)
        // a random stable system
        .def_static("generate_random", &LinearSys::generate_random, py::arg("rng"),
                    py::arg("state_dimension") = py::none(),
                    py::arg("input_dimension") = py::none(),
                    py::arg("output_dimension") = py::none(), py::arg("real_interval") = py::none(),
                    py::arg("imaginary_interval") = py::none(),
                    "A random system with stable eigenvalues in a box of the complex plane")
        // the system as a nonlinear one
        .def("nonlinear_sys", &LinearSys::nonlinear_sys,
             "The system x' = A x as a NonlinearSys (without inputs)")
        // sampling and identification
        .def("linear_sys_dt", &LinearSys::linear_sys_dt, py::arg("time_step"),
             "The system sampled with time_step, the input held over a step: a LinearSysDT")
        .def_static(
            "identify",
            [](const Trajectory &trajectories, const std::string &alg, const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                const LinearFit fit = LinearSys::identify(
                    trajectories, step_algorithm<alg::LinearIdentify>(alg, options, "identify"));
                return py::make_tuple(fit.sys, values(fit.c));
            },
            py::arg("trajectories"), py::arg("alg") = "dmd",
            "identify(trajectories, alg='dmd' or 'opt', max_iterations=100): the fit (sys, c) of "
            "x' = A x + B u + c")
        .def("validate", &LinearSys::validate, py::arg("problem"),
             "The checks of a reach problem against the system")
        .def(
            "verify",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // verify needs the specifications
                const LinearSys &sys = py::cast<const LinearSys &>(self);
                const std::vector<Specification> specs =
                    py::cast<std::vector<Specification>>(required(kwargs, "specs", "verify"));
                return run_with_kwargs<ReachProblem, alg::LinearVerify>(
                    self, "verify", args, kwargs, {"specs"},
                    [&](const ReachProblem &p, const alg::LinearVerify &a) {
                        return py::cast(sys.verify(p, specs, a));
                    });
            },
            "verify(initial_set=R0, input_set=U, t_final=T, specs=[...], "
            "alg='reach_avoid_support_function', 'reach_avoid_zonotope' or 'reach_avoid_krylov'): "
            "whether every "
            "specification holds for the outputs up to t_final");
    // a canonical form holds a system, bound just now
    canonical.def_readonly("sys", &CanonicalForm::sys, "The system with B = I");
}

// LevelSet and Taylm ------------------------------------------------------------------------------

/// The comparison of a constraint from its CORA string.
CompOp comp_op_of(const std::string &op) {
    if (op == "<=") return CompOp::le;
    if (op == "<") return CompOp::lt;
    if (op == "==") return CompOp::eq;
    CORA_FAIL(Error::wrong_value, "LevelSet: a comparison is '<=', '<' or '==', got '" + op + "'");
}

/// The CORA string of a comparison.
const char *comp_op_name(CompOp op) {
    return op == CompOp::le ? "<=" : op == CompOp::lt ? "<" : "==";
}


/// An invariant or a guard from Python: a level set or a polytope.
Region region_of(const py::object &o) {
    if (py::isinstance<LevelSet>(o)) return py::cast<LevelSet>(o);
    return py::cast<Polytope>(o);
}

void bind_level_set(py::module_ &m) {
    // a level set is built from expressions and strings, and queried with arrays or boxes
    py::class_<LevelSet, ContSet>(m, "LevelSet",
                                  "The level set {x | f_i(x) ~ 0}: every constraint f_i (an Expr "
                                  "of the states) holds with its comparison '<=', '<' or '=='.")
        .def(py::init(
                 [](const std::vector<Expr> &eq, int64_t n, const std::vector<std::string> &ops) {
                     std::vector<CompOp> o;
                     o.reserve(ops.size());
                     for (const std::string &s : ops) o.push_back(comp_op_of(s));
                     return LevelSet(eq, n, std::move(o));
                 }),
             py::arg("eq"), py::arg("n"), py::arg("ops"),
             "Constraints eq[i] ops[i] 0 on n states; ops are '<=', '<' or '=='")
        .def(py::init([](const Expr &eq, int64_t n, const std::string &op) {
                 return LevelSet(eq, n, comp_op_of(op));
             }),
             py::arg("eq"), py::arg("n"), py::arg("op"), "One constraint eq op 0 on n states")
        // the two constants, the constraints and the queries
        .def_static("empty", &LevelSet::empty, py::arg("n"), "The empty set of n dimensions")
        .def_static("inf", &LevelSet::inf, py::arg("n"), "The whole space of n dimensions")
        .def_property_readonly("num_equations", &LevelSet::num_equations,
                               "The number of constraints")
        .def_property_readonly(
            "comp_ops",
            [](const LevelSet &L) {
                std::vector<std::string> out;
                for (const CompOp op : L.comp_ops()) out.emplace_back(comp_op_name(op));
                return out;
            },
            "The comparisons of the constraints")
        // the values and the derivatives of the constraints
        .def("gradient", &LevelSet::gradient, py::arg("i"), py::arg("j"),
             "The derivative of constraint i with respect to state j")
        // fun_han takes points or a box
        .def(
            "fun_han",
            [](const LevelSet &L, const py::object &x) -> py::object {
                if (py::isinstance<Interval>(x)) return py::cast(L.fun_han(py::cast<Interval>(x)));
                return matrix(L.fun_han(point_of(x, "the points")));
            },
            py::arg("x"), "The constraints at the points x (n, N), or over the box x")
        // contains takes points or a box
        .def(
            "contains",
            [](const LevelSet &L, const py::object &S, const std::string &method, Tol tol) {
                if (py::isinstance<Interval>(S))
                    return L.contains(py::cast<Interval>(S), method, tol);
                return L.contains(point_of(S, "the points"), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "Whether all points (N, n), or the box S, satisfy every constraint")
        // is_intersecting goes through the box of the other set
        .def(
            "is_intersecting",
            [](const LevelSet &L, const py::object &S, const std::string &method, Tol tol) {
                return L.is_intersecting(set_of(S).get(), method, tol);
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            "False if the box of S shows that S and the level set are disjoint")
        // the contractor, the complement and the split
        .def("tighten_domain", &LevelSet::tighten_domain, py::arg("I"),
             py::arg("type") = "forwardBackward",
             "The box I cut to the solutions of f = 0, or None if there are none")
        // the intersection with a polynomial zonotope
        .def("intersect", &LevelSet::intersect, py::arg("S"),
             "A polynomial zonotope that holds the intersection with S (one '==' constraint), or "
             "None if the contraction of the box of S shows it empty")
        // the complement of an inequality
        .def("complement", &LevelSet::complement,
             "The complement of a single '<' or '<=' constraint")
        // the equality part and the rest
        .def("split_equality", &LevelSet::split_equality,
             "The equality part and the inequality part, None for a part without constraints");
    // numpy raises on an operator instead of making an object array
    m.attr("LevelSet").attr("__array_ufunc__") = py::none();
}

void bind_taylm(py::module_ &m) {
    py::class_<Taylm>(m, "Taylm",
                      "A Taylor model p(a) + [r1, r2] over variables a_i in [-1, 1]: an enclosure "
                      "of the range of an expression.")
        // the factories, one model per coordinate
        .def_static("constant", &Taylm::constant, py::arg("c"), py::arg("vars"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder,
                    "The constant c in vars variables")
        .def_static("from_interval", &Taylm::from_interval, py::arg("I"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder,
                    "One model per coordinate of the box I")
        .def_static("from_zonotope", &Taylm::from_zonotope, py::arg("Z"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder,
                    "One model per coordinate of the zonotope Z")
        .def_static("from_range", &Taylm::from_range, py::arg("lo"), py::arg("hi"), py::arg("vars"),
                    py::arg("max_order") = Taylm::kDefaultMaxOrder,
                    "The model with no dependency that holds [lo, hi]")
        // an expression on models, and the data of a model
        .def_static("evaluate", &Taylm::evaluate, py::arg("f"), py::arg("x"),
                    "The expression f on the models x, one per state")
        .def_property_readonly("num_vars", &Taylm::num_vars, "The number of variables")
        .def_property_readonly("max_order", &Taylm::max_order, "The degree of the polynomial part")
        // the range and the arithmetic
        .def(
            "bounds",
            [](const Taylm &t) {
                const auto b = t.bounds();
                return std::make_pair(b[0], b[1]);
            },
            "The bounds (lo, hi) of the model")
        .def("interval", &Taylm::interval, "The bounds as a box of one dimension")
        .def("plus", py::overload_cast<const Taylm &>(&Taylm::plus, py::const_), py::arg("S"),
             "The sum with a model")
        .def("plus", py::overload_cast<double>(&Taylm::plus, py::const_), py::arg("s"),
             "The sum with a number")
        .def("minus", py::overload_cast<const Taylm &>(&Taylm::minus, py::const_), py::arg("S"),
             "The difference with a model")
        .def("minus", py::overload_cast<double>(&Taylm::minus, py::const_), py::arg("s"),
             "The difference with a number")
        // products, powers and the operators
        .def("times", py::overload_cast<const Taylm &>(&Taylm::times, py::const_), py::arg("S"),
             "The product with a model")
        .def("times", py::overload_cast<double>(&Taylm::times, py::const_), py::arg("s"),
             "The product with a number")
        .def("power", &Taylm::power, py::arg("n"), "The n-th power, n >= 0")
        .def("uminus", &Taylm::uminus, "The negated model")
        .def("__add__", [](const Taylm &a, const Taylm &b) { return a + b; })
        .def("__sub__", [](const Taylm &a, const Taylm &b) { return a - b; })
        .def("__mul__", [](const Taylm &a, const Taylm &b) { return a * b; })
        .def("__neg__", [](const Taylm &a) { return -a; })
        .def("__pow__", &Taylm::power, py::arg("n"))
        // a number from either side, as NumPy's scalars
        .def("__add__", [](const Taylm &a, double s) { return a.plus(s); })
        .def("__radd__", [](const Taylm &a, double s) { return a.plus(s); })
        .def("__sub__", [](const Taylm &a, double s) { return a.minus(s); })
        .def("__rsub__", [](const Taylm &a, double s) { return a.uminus().plus(s); })
        .def("__mul__", [](const Taylm &a, double s) { return a.times(s); })
        .def("__rmul__", [](const Taylm &a, double s) { return a.times(s); });
    // numpy defers to the operators above instead of making an object array
    m.attr("Taylm").attr("__array_ufunc__") = py::none();
}

/// The dynamics as symbolic expressions: `x` is a list of Expr, `f(x)` a list of Expr or numbers.
void bind_nonlinear_sys(py::module_ &m) {
    // the results of the steps
    py::class_<Linearized>(m, "Linearized", "The affine system of a step (CORA's linearize).")
        .def_property_readonly(
            "x_star", [](const Linearized &l) { return values(l.x_star); },
            "The expansion point of the state")
        .def_property_readonly(
            "u_star", [](const Linearized &l) { return values(l.u_star); },
            "The expansion point of the input")
        .def_property_readonly(
            "f0", [](const Linearized &l) { return values(l.f0); }, "f at the expansion point")
        // the affine system and its input
        .def_readonly("sys", &Linearized::sys, "x' = A x + u")
        .def_readonly("U", &Linearized::U, "The centered input set in the state space")
        .def_property_readonly(
            "u_const", [](const Linearized &l) { return values(l.u_const); }, "The constant input");
    // one step of reach
    py::class_<NonlinearStep>(m, "NonlinearStep", "One step of init_reach or post.")
        .def_readonly("time_interval", &NonlinearStep::time_interval, "The set over the step")
        .def_readonly("time_point", &NonlinearStep::time_point, "The set at the end")
        .def_property_readonly(
            "error", [](const NonlinearStep &s) { return values(s.error.squeeze(-1)); },
            "The linearization error of the step");
    py::class_<Expr>(m, "Expr",
                     "A symbolic expression of the states, differentiated by the system.")
        .def(py::init<double>(), py::arg("value"))
        // the variables, the arithmetic and the derivative
        .def_static("var", &Expr::var, py::arg("i"), "The i-th state")
        .def("__add__", [](const Expr &a, const Expr &b) { return a + b; })
        .def("__radd__", [](const Expr &a, const Expr &b) { return b + a; })
        .def("__sub__", [](const Expr &a, const Expr &b) { return a - b; })
        .def("__rsub__", [](const Expr &a, const Expr &b) { return b - a; })
        .def("__mul__", [](const Expr &a, const Expr &b) { return a * b; })
        .def("__rmul__", [](const Expr &a, const Expr &b) { return b * a; })
        .def("__truediv__", [](const Expr &a, const Expr &b) { return a / b; })
        .def("__rtruediv__", [](const Expr &a, const Expr &b) { return b / a; })
        .def("__neg__", [](const Expr &a) { return -a; })
        .def(
            "__pow__", [](const Expr &a, int n) { return pow(a, n); }, py::arg("n"))
        .def(
            "__pow__", [](const Expr &a, double p) { return pow(a, p); }, py::arg("p"))
        .def("diff", &Expr::diff, py::arg("i"), "The derivative with respect to the i-th state")
        .def("eval", py::overload_cast<const std::vector<double> &>(&Expr::eval, py::const_),
             py::arg("x"), "The value at the point x (a list of numbers)");
    py::implicitly_convertible<double, Expr>();
    // numbers convert to expressions
    py::implicitly_convertible<int, Expr>();
    // the functions of expressions
    m.def(
        "sin", [](const Expr &a) { return sin(a); }, py::arg("e"),
        "The sine of a symbolic expression");
    m.def(
        "cos", [](const Expr &a) { return cos(a); }, py::arg("e"),
        "The cosine of a symbolic expression");
    m.def(
        "exp", [](const Expr &a) { return exp(a); }, py::arg("e"),
        "The exponential of a symbolic expression");
    // tan and log
    m.def(
        "tan", [](const Expr &a) { return tan(a); }, py::arg("e"),
        "The tangent of a symbolic expression");
    m.def(
        "log", [](const Expr &a) { return log(a); }, py::arg("e"),
        "The natural logarithm of a symbolic expression");
    // the inverse functions and the hyperbolic ones
    m.def(
        "asin", [](const Expr &a) { return asin(a); }, py::arg("e"),
        "The arcsine of a symbolic expression");
    // the rest, one by one
    m.def(
        "acos", [](const Expr &a) { return acos(a); }, py::arg("e"),
        "The arccosine of a symbolic expression");
    m.def(
        "atan", [](const Expr &a) { return atan(a); }, py::arg("e"),
        "The arctangent of a symbolic expression");
    // the hyperbolic functions
    m.def(
        "sinh", [](const Expr &a) { return sinh(a); }, py::arg("e"),
        "The hyperbolic sine of a symbolic expression");
    m.def(
        "cosh", [](const Expr &a) { return cosh(a); }, py::arg("e"),
        "The hyperbolic cosine of a symbolic expression");
    m.def(
        "tanh", [](const Expr &a) { return tanh(a); }, py::arg("e"),
        "The hyperbolic tangent of a symbolic expression");
    // the inverse hyperbolic functions
    m.def(
        "asinh", [](const Expr &a) { return asinh(a); }, py::arg("e"),
        "The inverse hyperbolic sine of a symbolic expression");
    m.def(
        "acosh", [](const Expr &a) { return acosh(a); }, py::arg("e"),
        "The inverse hyperbolic cosine of a symbolic expression");
    m.def(
        "atanh", [](const Expr &a) { return atanh(a); }, py::arg("e"),
        "The inverse hyperbolic tangent of a symbolic expression");
    m.def(
        "sqrt", [](const Expr &a) { return sqrt(a); }, py::arg("e"),
        "The square root of a symbolic expression");

    py::class_<NonlinearSys>(m, "NonlinearSys", "The nonlinear system x' = f(x, u).")
        .def(
            py::init([](const py::function &f, int64_t dim, int64_t inputs) {
                // f runs once, here, on symbolic states (and inputs).
                if (inputs == 0)
                    return NonlinearSys(
                        [&f](const std::vector<Expr> &x) { return f(x).cast<std::vector<Expr>>(); },
                        dim);
                return NonlinearSys(
                    [&f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                        return f(x, u).cast<std::vector<Expr>>();
                    },
                    dim, inputs);
            }),
            py::arg("f"), py::arg("dim"), py::arg("inputs") = 0,
            "f(x) (f(x, u) with inputs > 0) returns the dim components of the right-hand side")
        .def_property_readonly("dim", &NonlinearSys::dim, "The number of states n")
        .def_property_readonly("input_dim", &NonlinearSys::input_dim, "The number of inputs m")
        // the linearization and the steps of reach
        .def(
            "linearize",
            [](const NonlinearSys &sys, const Zonotope &R, double time_step,
               const std::optional<Zonotope> &U) { return sys.linearize(R, U, time_step); },
            py::arg("R"), py::arg("time_step"), py::arg("U") = py::none(),
            "The affine system of a step from R with the input set U (CORA's linearize)")
        .def(
            "init_reach",
            [](const NonlinearSys &sys, const Zonotope &R0, const std::optional<Zonotope> &U,
               const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                // the options as keywords, as LinearSys.init_reach takes them
                return sys.init_reach(
                    R0, U, step_algorithm<alg::NonlinearReach>(alg, options, "init_reach"));
            },
            py::arg("R0"), py::arg("U") = py::none(), py::arg("alg") = "linearization",
            "The first step of reach (options as keywords)")
        .def(
            "post",
            [](const NonlinearSys &sys, const NonlinearStep &step, const std::optional<Zonotope> &U,
               const std::string &alg, const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.post(step, U, step_algorithm<alg::NonlinearReach>(alg, options, "post"));
            },
            py::arg("step"), py::arg("U") = py::none(), py::arg("alg") = "linearization",
            "The step after `step`, with the options of init_reach")
        // reach and the simulations, with keyword arguments
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                return run_with_kwargs<ReachProblem, alg::NonlinearReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem &p, const alg::NonlinearReach &a) {
                        // reach of a nonlinear system with keyword arguments
                        return py::cast(sys.reach(p, a));
                    });
            },
            "reach(initial_set=X0, input_set=U, t_final=T, alg='linearization', time_step=dt, "
            "taylor_terms=4, zonotope_order=50, tensor_order=2, error_order, intermediate_order): "
            "the reachable sets; alg='linearization_adaptive' (zeta_z, ...) chooses the step "
            "sizes itself, and the result has their times")
        // the simulations
        .def(
            "simulate",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                return run_with_kwargs<SimulationProblem, alg::NonlinearSimulate>(
                    self, "simulate", args, kwargs, {},
                    [&](const SimulationProblem &p, const alg::NonlinearSimulate &a) {
                        return stack_time(sys.simulate(p, a));
                    });
            },
            "simulate(initial_state=x0 (N, n), t_final=T, time_step=dt, max_step=1e-3): the "
            "states (steps + 1, n, N), time first; classical Runge-Kutta")
        .def(
            "simulate_random",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // random simulations of the nonlinear system
                const NonlinearSys &sys = py::cast<const NonlinearSys &>(self);
                const int64_t points =
                    py::cast<int64_t>(required(kwargs, "points", "simulate_random"));
                cora::Rng &rng = py::cast<cora::Rng &>(required(kwargs, "rng", "simulate_random"));
                return run_with_kwargs<RandomSimulationProblem, alg::NonlinearSimulate>(
                    self, "simulate_random", args, kwargs, {"points", "rng"},
                    [&](const RandomSimulationProblem &p, const alg::NonlinearSimulate &a) {
                        return stack_time(sys.simulate_random(p, a, points, rng));
                    });
            },
            "simulate_random(initial_set=X0, t_final=T, time_step=dt, points=N, rng=rng)");
}

/// The discrete-time nonlinear systems x(k+1) = f(x, u), y = g(x, u).
void bind_nonlinear_sys_dt(py::module_ &m) {
    py::class_<DiscreteStep>(m, "DiscreteStep", "One step of NonlinearSysDT post or output_set.")
        .def_readonly("set", &DiscreteStep::set, "The set after the step")
        .def_readonly("error", &DiscreteStep::error, "The linearization error that was added");
    py::class_<ReachSetDT>(m, "ReachSetDT", "The reachable sets of a discrete-time system.")
        .def_readonly("time_step", &ReachSetDT::time_step, "the sampling time")
        .def_readonly("states", &ReachSetDT::states, "states[k] at k*time_step")
        .def_readonly("outputs", &ReachSetDT::outputs, "outputs[k] at k*time_step")
        .def_readonly("error_states", &ReachSetDT::error_states,
                      "the error of each step (CORA's L_x)")
        .def_readonly("error_outputs", &ReachSetDT::error_outputs,
                      "the error of each output set (CORA's L_y)");
    py::class_<NonlinearSysDT>(m, "NonlinearSysDT",
                               "The discrete-time nonlinear system x(k+1) = f(x(k), u(k)).")
        .def(py::init([](const py::function &f, int64_t dim, double time_step, int64_t inputs,
                         const std::optional<py::function> &g, int64_t outputs) {
                 // f (and g) run once, here, on symbolic states and inputs
                 const auto rows = [](const py::function &fn) {
                     return [fn](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                         return (u.empty() ? fn(x) : fn(x, u)).cast<std::vector<Expr>>();
                     };
                 };
                 if (!g) return NonlinearSysDT(rows(f), dim, inputs, time_step);
                 return NonlinearSysDT(rows(f), dim, inputs, time_step, rows(*g), outputs);
             }),
             py::arg("f"), py::arg("dim"), py::arg("time_step"), py::arg("inputs") = 0,
             py::arg("g") = py::none(), py::arg("outputs") = 0,
             "f(x) (f(x, u) with inputs > 0) returns the dim components of the step map; g the "
             "output equation of `outputs` components (default y = x)")
        .def_property_readonly("dim", &NonlinearSysDT::dim, "The number of states n")
        .def_property_readonly("input_dim", &NonlinearSysDT::input_dim, "The number of inputs m")
        .def_property_readonly("output_dim", &NonlinearSysDT::output_dim, "The number of outputs")
        .def_property_readonly("time_step", &NonlinearSysDT::time_step, "The sampling time")
        .def(
            "next_state",
            [](const NonlinearSysDT &sys, const py::object &x, const py::object &u) {
                // f at the rows of x, with the input
                return values(sys.next_state(
                    point_of(x, "x"),
                    u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "u"))));
            },
            py::arg("x"), py::arg("u") = py::none(), "f at the rows x (N, n) and the input u")
        .def(
            "output",
            [](const NonlinearSysDT &sys, const py::object &x, const py::object &u) {
                return values(sys.output(point_of(x, "x"),
                                         u.is_none() ? std::nullopt
                                                     : std::optional<Tensor>(point_of(u, "u"))));
                // g is read the same way
            },
            py::arg("x"), py::arg("u") = py::none(), "g at the rows x (N, n) and the input u")
        .def(
            "post",
            [](const NonlinearSysDT &sys, const Zonotope &R, const std::optional<Zonotope> &U,
               const py::kwargs &kwargs) {
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.post(
                    R, U,
                    std::get<alg::DiscreteLinearization>(
                        step_algorithm<alg::DiscreteReach>("linearization", options, "post")));
                // the output set takes the same options
            },
            py::arg("R"), py::arg("U") = py::none(),
            "The step from R with the input set U (options as keywords)")
        .def(
            "output_set",
            [](const NonlinearSysDT &sys, const Zonotope &R, const std::optional<Zonotope> &U,
               const py::kwargs &kwargs) {
                // the options are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return sys.output_set(
                    R, U,
                    std::get<alg::DiscreteLinearization>(step_algorithm<alg::DiscreteReach>(
                        "linearization", options, "output_set")));
            },
            py::arg("R"), py::arg("U") = py::none(),
            "The set of the outputs over R and U (options as keywords)")
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // the problem and the options are read from the keywords
                const NonlinearSysDT &sys = py::cast<const NonlinearSysDT &>(self);
                return run_with_kwargs<ReachProblem, alg::DiscreteReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem &p, const alg::DiscreteReach &a) {
                        return py::cast(sys.reach(p, std::get<alg::DiscreteLinearization>(a)));
                    });
            },
            "reach(initial_set=X0, input_set=U, t_final=T, zonotope_order=50, tensor_order=2, "
            "error_order=1, tensor_order_output=2, compute_output_set=True): the sets at the "
            "multiples of the sampling time")
        // the trajectories, with the input as an array or a list of arrays
        .def(
            "simulate",
            [](const NonlinearSysDT &sys, const py::object &initial_state, double t_final,
               const py::object &input, const py::object &input_signal,
               bool with_output) -> std::map<std::string, py::object> {
                DiscreteSimulationProblem p{.initial_state =
                                                point_of(initial_state, "initial_state"),
                                            .t_final = t_final,
                                            .with_output = with_output};
                if (!input.is_none()) p.input = point_of(input, "input");
                if (!input_signal.is_none()) {
                    // one input (N, m) or (m) per step
                    std::vector<Tensor> signal;
                    for (const py::handle &u : input_signal)
                        signal.push_back(point_of(u, "input_signal"));
                    p.input_signal = std::move(signal);
                }
                const DiscreteTrajectory T = sys.simulate(p);
                std::map<std::string, py::object> out;
                out["x"] = stack_time(T.x);
                if (with_output) out["y"] = stack_time(T.y);
                return out;
            },
            py::arg("initial_state"), py::arg("t_final"), py::arg("input") = py::none(),
            py::arg("input_signal") = py::none(), py::arg("with_output") = false,
            "simulate(initial_state (N, n), t_final, input=u or (N, m), input_signal=[u_0, ...], "
            "with_output=False): {'x': states (steps + 1, N, n), time first, 'y': the outputs}");
}

/// An optional array from Python: None, or a point as point_of reads it.
std::optional<Tensor> optional_array(const py::object &o, const char *what) {
    if (o.is_none()) return std::nullopt;
    return point_of(o, what);
}

/// An optional array to Python: None, or the array of its backend.
py::object optional_values(const std::optional<Tensor> &t) {
    return t ? values(*t) : py::object(py::none());
}

/// The uncertain sets of a discrete-time linear system, from keywords.
DiscreteProblem discrete_problem(const std::optional<Zonotope> &initial_set,
                                 const std::optional<Zonotope> &input_set,
                                 const std::optional<Zonotope> &disturbance_set,
                                 const std::optional<Zonotope> &noise_set, const py::object &input,
                                 double t_final) {
    return DiscreteProblem{
        initial_set, input_set, disturbance_set, noise_set, optional_array(input, "input"),
        t_final};
}

/// Trajectories, the discrete-time linear system, and conformance and identification.
void bind_conformance(py::module_ &m) {
    py::class_<DataPoints>(m, "DataPoints", "Data points of trajectories, one per row.")
        .def_property_readonly(
            "x", [](const DataPoints &P) { return values(P.x); }, "the states (N, n)")
        .def_property_readonly(
            "x_next", [](const DataPoints &P) { return values(P.x_next); }, "the successors (N, n)")
        // the derivatives and the inputs are absent unless asked
        .def_property_readonly(
            "dx",
            [](const DataPoints &P) {
                return optional_values(P.dx.defined() ? std::optional<Tensor>(P.dx) : std::nullopt);
            },
            "the derivatives (N, n), or None")
        .def_property_readonly(
            "u",
            [](const DataPoints &P) {
                return optional_values(P.u.defined() ? std::optional<Tensor>(P.u) : std::nullopt);
            },
            "the inputs (N, m), or None");
    py::class_<Trajectory>(m, "Trajectory",
                           "Trajectories that share the time points (CORA's trajectory, batched).")
        .def(py::init([](const py::object &u, const py::object &x, const py::object &y,
                         std::vector<double> t, std::optional<double> time_step, std::string name) {
                 // the arrays as they come: torch keeps its device and its gradients
                 return Trajectory(optional_array(u, "u"), optional_array(x, "x"),
                                   optional_array(y, "y"), std::move(t), time_step,
                                   std::move(name));
             }),
             py::arg("u") = py::none(), py::arg("x") = py::none(), py::arg("y") = py::none(),
             py::arg("t") = std::vector<double>(), py::arg("time_step") = py::none(),
             py::arg("name") = "",
             "u (M, K_u, m), x (M, S, K, n), y (M, S, K, p); lower ranks mean one trajectory "
             "(and one realization); t (K) or time_step gives the times")
        // the arrays of the trajectories, as given
        .def_property_readonly(
            "u", [](const Trajectory &T) { return optional_values(T.u()); }, "the inputs, or None")
        .def_property_readonly(
            "x", [](const Trajectory &T) { return optional_values(T.x()); }, "the states, or None")
        .def_property_readonly(
            "y", [](const Trajectory &T) { return optional_values(T.y()); }, "the outputs, or None")
        .def_property_readonly("t", &Trajectory::t, "the time points")
        .def_property_readonly("time_step", &Trajectory::time_step, "the mean time step")
        .def_property_readonly("name", &Trajectory::name, "the name")
        // the counts
        .def_property_readonly("num_trajectories", &Trajectory::num_trajectories,
                               "the number M of trajectories")
        .def_property_readonly("num_samples", &Trajectory::num_samples,
                               "the realizations S of each trajectory")
        .def_property_readonly("num_steps", &Trajectory::num_steps, "the time points K")
        .def_property_readonly("constant_time_step", &Trajectory::constant_time_step,
                               "whether every step equals time_step")
        // the operations of the trajectories
        .def(
            "initial_state", [](const Trajectory &T) { return values(T.initial_state()); },
            "The initial states (M, n)")
        .def_static("concat", &Trajectory::concat, py::arg("parts"),
                    "All trajectories as one object, the shorter ones padded with NaN")
        .def("uniform_time_step", &Trajectory::uniform_time_step, py::arg("time_step") = py::none(),
             "The trajectories resampled at the multiples of time_step by linear interpolation")
        .def("data_points", &Trajectory::data_points, py::arg("derivatives") = true,
             "The pairs of successive states with their inputs (and derivatives)");
    // the problems and the results of conformance
    py::class_<DiscreteProblem>(m, "DiscreteProblem",
                                "The uncertain sets of a discrete-time linear system.")
        .def(py::init(&discrete_problem), py::arg("initial_set") = py::none(),
             py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
             py::arg("noise_set") = py::none(), py::arg("input") = py::none(),
             py::arg("t_final") = 0.0, "R0, U, W, V, the nominal input of reach and the horizon")
        .def_readonly("initial_set", &DiscreteProblem::initial_set, "R0")
        .def_readonly("input_set", &DiscreteProblem::input_set, "U, or None")
        .def_readonly("disturbance_set", &DiscreteProblem::disturbance_set, "W, or None")
        .def_readonly("noise_set", &DiscreteProblem::noise_set, "V, or None")
        .def_readonly("t_final", &DiscreteProblem::t_final, "the horizon");
    // the conformant sets and the cost with its gradient
    py::class_<ConformResult>(m, "ConformResult", "What conform returns.")
        .def_readonly("sets", &ConformResult::sets, "the conformant sets (a DiscreteProblem)")
        .def_property_readonly(
            "cost", [](const ConformResult &r) { return values(r.cost); },
            "the optimal cost; on torch with the gradient of the optimal value")
        .def_property_readonly(
            "scaling", [](const ConformResult &r) { return values(r.scaling); },
            "the scaling factors of the generators")
        .def_property_readonly(
            "deviations", [](const ConformResult &r) { return values(r.deviations); },
            "y - y_nom (M, S, K, p) of the new centers")
        .def_readonly("feasible", &ConformResult::feasible, "whether conformant sets exist")
        .def_readonly("outliers", &ConformResult::outliers,
                      "the test cases left outside the sets (num_outliers > 0)");
    // the result of the check
    py::class_<ConformCheck>(m, "ConformCheck", "What isconform returns.")
        // conformance synthesis and checking
        .def_readonly("conform", &ConformCheck::conform, "whether every measurement is inside")
        .def_property_readonly(
            "deviations", [](const ConformCheck &c) { return values(c.deviations); },
            "y - y_nom (M, S, K, p)")
        .def_property_readonly(
            "inside", [](const ConformCheck &c) { return values(c.inside); },
            "1 where a measurement is inside (M, S, K)")
        .def("__bool__", [](const ConformCheck &c) { return c.conform; }, "conform");
    // the system and its operations
    py::class_<LinearSysDT>(m, "LinearSysDT",
                            "The system x(k+1) = A x + B u + c + E w, y = C x + D u + k + F v.")
        .def(py::init([](const py::object &A, double time_step, const py::object &B,
                         const py::object &c, const py::object &C, const py::object &D,
                         const py::object &k, const py::object &E, const py::object &F) {
                 // every matrix but A may be absent
                 return LinearSysDT(matrix_of(A, "A"), optional_array(B, "B"),
                                    optional_array(c, "c"), optional_array(C, "C"),
                                    optional_array(D, "D"), optional_array(k, "k"),
                                    optional_array(E, "E"), optional_array(F, "F"), time_step);
             }),
             py::arg("A"), py::arg("time_step"), py::arg("B") = py::none(),
             py::arg("c") = py::none(), py::arg("C") = py::none(), py::arg("D") = py::none(),
             py::arg("k") = py::none(), py::arg("E") = py::none(), py::arg("F") = py::none(),
             "A (n, n), the sampling time, and the optional B, c, C, D, k, E, F")
        // the matrices
        .def_property_readonly(
            "A", [](const LinearSysDT &s) { return values(s.A()); }, "the system matrix")
        .def_property_readonly(
            "B", [](const LinearSysDT &s) { return optional_values(s.B()); }, "B, or None")
        .def_property_readonly(
            "c", [](const LinearSysDT &s) { return optional_values(s.c()); }, "c, or None")
        .def_property_readonly(
            "C", [](const LinearSysDT &s) { return optional_values(s.C()); }, "C, or None")
        .def_property_readonly(
            "D", [](const LinearSysDT &s) { return optional_values(s.D()); }, "D, or None")
        .def_property_readonly(
            "k", [](const LinearSysDT &s) { return optional_values(s.k()); }, "k, or None")
        .def_property_readonly(
            "E", [](const LinearSysDT &s) { return optional_values(s.E()); }, "E, or None")
        .def_property_readonly(
            "F", [](const LinearSysDT &s) { return optional_values(s.F()); }, "F, or None")
        // the sampling time and the dimensions
        .def_property_readonly("time_step", &LinearSysDT::time_step, "the sampling time")
        .def_property_readonly("dim", &LinearSysDT::dim, "the number of states n")
        .def_property_readonly("input_dim", &LinearSysDT::input_dim, "the number of inputs m")
        .def_property_readonly("output_dim", &LinearSysDT::output_dim, "the number of outputs p")
        // runs, sets and the GO model
        .def(
            "simulate",
            [](const LinearSysDT &s, const py::object &x0, double t_final, const py::object &u,
               const py::object &w, const py::object &v) {
                return s.simulate(point_of(x0, "x0"), t_final, optional_array(u, "u"),
                                  optional_array(w, "w"), optional_array(v, "v"));
            },
            py::arg("x0"), py::arg("t_final"), py::arg("u") = py::none(), py::arg("w") = py::none(),
            py::arg("v") = py::none(),
            "Runs from the rows of x0 (M, n): a Trajectory with u, x and y")
        // the reachable sets with the standard algorithm
        .def(
            "reach",
            [](const LinearSysDT &s, const Zonotope &initial_set, double t_final,
               const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &disturbance_set,
               const std::optional<Zonotope> &noise_set, const py::object &input,
               int zonotope_order) {
                return s.reach(discrete_problem(initial_set, input_set, disturbance_set, noise_set,
                                                input, t_final),
                               alg::DiscreteStandard{.zonotope_order = zonotope_order});
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
            py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("input") = py::none(), py::arg("zonotope_order") = 50,
            "The reachable states and outputs at the multiples of the sampling time")
        // the GO model as a dict
        .def(
            "compute_go",
            [](const LinearSysDT &s, int64_t steps, const py::object &x0, const py::object &u) {
                const GOModel G =
                    s.compute_go(steps, optional_array(x0, "x0"), optional_array(u, "u"));
                py::dict out;
                out["A"] = values(G.A);
                out["B"] =
                    optional_values(G.B.defined() ? std::optional<Tensor>(G.B) : std::nullopt);
                out["C"] = values(G.C);
                out["D"] =
                    optional_values(G.D.defined() ? std::optional<Tensor>(G.D) : std::nullopt);
                out["x"] = optional_values(G.x);
                out["y"] = optional_values(G.y);
                return out;
            },
            py::arg("steps"), py::arg("x0") = py::none(), py::arg("u") = py::none(),
            "The GO matrices A, B, C, D and the nominal run x, y as a dict")
        // identification, a static method
        .def_static(
            "identify",
            [](const Trajectory &trajectories, const std::string &alg,
               std::optional<double> time_step, const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return LinearSysDT::identify(
                    trajectories, step_algorithm<alg::LinearIdentify>(alg, options, "identify"),
                    time_step);
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("time_step") = py::none(),
            "identify(trajectories, alg='dmd' or 'opt', time_step=None, max_iterations=100): the "
            "system [A c B] fit to the states")
        // conformance synthesis and checking
        .def(
            "conform",
            [](const LinearSysDT &s, const Trajectory &test_suite, const Zonotope &initial_set,
               const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &disturbance_set,
               const std::optional<Zonotope> &noise_set, double t_final, const std::string &alg,
               const py::kwargs &kwargs) {
                // the options of the algorithm are the keywords
                py::dict options;
                for (const auto &item : kwargs) options[item.first] = item.second;
                return s.conform(test_suite,
                                 discrete_problem(initial_set, input_set, disturbance_set,
                                                  noise_set, py::none(), t_final),
                                 step_algorithm<alg::Conform>(alg, options, "conform"));
            },
            py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
            py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("t_final") = 0.0, py::arg("alg") = "white",
            "conform(test_suite, initial_set, input_set, disturbance_set, noise_set, t_final, "
            "constraints='gen', robustness, a_min, a_max, cp_lim, weights): the conformant sets")
        // the check against the sets of a problem
        .def(
            "isconform",
            [](const LinearSysDT &s, const Trajectory &test_suite, const Zonotope &initial_set,
               const std::optional<Zonotope> &input_set,
               const std::optional<Zonotope> &disturbance_set,
               const std::optional<Zonotope> &noise_set, double t_final, Tol tol) {
                return s.isconform(test_suite,
                                   discrete_problem(initial_set, input_set, disturbance_set,
                                                    noise_set, py::none(), t_final),
                                   tol);
            },
            py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
            py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
            py::arg("t_final") = 0.0, py::arg("tol") = py::none(),
            "Whether every measurement lies in its reachable output set (a ConformCheck)");
}

/// The GO model as a dict: A, B, C, D, the nominal run x, y and the error maps E, F (or None).
py::dict go_dict(const GOModel &G) {
    const auto maybe = [](const Tensor &t) {
        return optional_values(t.defined() ? std::optional<Tensor>(t) : std::nullopt);
    };
    py::dict out;
    out["A"] = maybe(G.A);
    out["B"] = maybe(G.B);
    out["C"] = maybe(G.C);
    out["D"] = maybe(G.D);
    // the nominal run and the maps of the linearization errors
    out["x"] = optional_values(G.x);
    out["y"] = optional_values(G.y);
    out["E"] = optional_values(G.E);
    out["F"] = optional_values(G.F);
    return out;
}

/// The templates of identify from keywords: the kind, whether the inputs enter linearly, phi.
IdentifyBasis identify_basis(const std::string &basis, bool input_affine, const py::object &phi) {
    IdentifyBasis b{.kind = basis, .input_affine = input_affine};
    if (!phi.is_none()) {
        // phi(x, u) returns a list of Expr; it runs on symbolic states and inputs
        const py::function fn = phi.cast<py::function>();
        b.phi = [fn](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return fn(x, u).cast<std::vector<Expr>>();
        };
    }
    return b;
}

/// The keywords as a dict (the options of an algorithm).
py::dict algorithm_options(const py::kwargs &kwargs) {
    py::dict options;
    for (const auto &item : kwargs) options[item.first] = item.second;
    return options;
}

/// conform(test_suite, initial_set, ...) of a system S with the options as keywords.
template <class S>
void def_conform(py::class_<S> &c, const char *doc) {
    c.def(
        "conform",
        [](const S &s, const Trajectory &test_suite, const Zonotope &initial_set,
           const std::optional<Zonotope> &input_set, const std::optional<Zonotope> &disturbance_set,
           const std::optional<Zonotope> &noise_set, double t_final, const std::string &alg,
           const py::kwargs &kwargs) {
            return s.conform(
                test_suite,
                discrete_problem(initial_set, input_set, disturbance_set, noise_set, py::none(),
                                 t_final),
                step_algorithm<alg::Conform>(alg, algorithm_options(kwargs), "conform"));
        },
        py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
        py::arg("disturbance_set") = py::none(), py::arg("noise_set") = py::none(),
        py::arg("t_final") = 0.0, py::arg("alg") = "white", doc);
}

/// Identification of nonlinear systems, the ARX models and the conversions.
void bind_identification(py::module_ &m) {
    // identify of the nonlinear systems, added to their classes
    auto nonlinear = py::reinterpret_borrow<py::class_<NonlinearSys>>(py::type::of<NonlinearSys>());
    nonlinear.def_static(
        "identify",
        [](const Trajectory &T, const std::string &alg, const std::string &basis, bool input_affine,
           const py::object &phi, const py::kwargs &kwargs) {
            return NonlinearSys::identify(
                T,
                step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
                identify_basis(basis, input_affine, phi));
        },
        py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("basis") = "trig",
        py::arg("input_affine") = true, py::arg("phi") = py::none(),
        "identify(trajectories, alg='dmd', 'opt', 'sparse' or 'nested', basis='trig', "
        "input_affine=True, phi=None, options): x' = Theta phi(x, u) fit to the states");
    // and of the discrete-time ones, with the sampling time
    auto discrete =
        py::reinterpret_borrow<py::class_<NonlinearSysDT>>(py::type::of<NonlinearSysDT>());
    discrete.def_static(
        "identify",
        [](const Trajectory &T, const std::string &alg, const std::string &basis, bool input_affine,
           const py::object &phi, std::optional<double> time_step, const py::kwargs &kwargs) {
            return NonlinearSysDT::identify(
                T,
                step_algorithm<alg::NonlinearIdentify>(alg, algorithm_options(kwargs), "identify"),
                identify_basis(basis, input_affine, phi), time_step);
        },
        py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("basis") = "trig",
        py::arg("input_affine") = true, py::arg("phi") = py::none(),
        py::arg("time_step") = py::none(),
        "identify(trajectories, alg='dmd', 'opt', 'sparse' or 'nested', basis='trig', "
        "input_affine=True, phi=None, time_step=None, options): x+ = Theta phi(x, u)");
    // the linear ARX model
    py::class_<LinearARX>(m, "LinearARX",
                          "The linear ARX model y(k) = sum A_i y(k-i) + sum B_i u(k-i).")
        .def(py::init([](const py::object &A_bar, const py::object &B_bar, double time_step) {
                 return LinearARX(point_of(A_bar, "A_bar"), point_of(B_bar, "B_bar"), time_step);
             }),
             py::arg("A_bar"), py::arg("B_bar"), py::arg("time_step"),
             "A_bar (p, q, q), B_bar (p + 1, q, m) and the sampling time")
        .def_property_readonly(
            "A_bar", [](const LinearARX &s) { return values(s.A_bar()); }, "A_1..A_p (p, q, q)")
        .def_property_readonly(
            "B_bar", [](const LinearARX &s) { return values(s.B_bar()); }, "B_0..B_p (p + 1, q, m)")
        // the sampling time and the dimensions
        .def_property_readonly("time_step", &LinearARX::time_step, "the sampling time")
        .def_property_readonly("order", &LinearARX::order, "the order p")
        .def_property_readonly("output_dim", &LinearARX::output_dim, "the outputs q")
        .def_property_readonly("input_dim", &LinearARX::input_dim, "the inputs m")
        .def_property_readonly("dim", &LinearARX::dim, "p q, the window of outputs")
        .def(
            "simulate",
            [](const LinearARX &s, const py::object &y0, double t_final, const py::object &u) {
                return s.simulate(point_of(y0, "y0"), t_final, optional_array(u, "u"));
            },
            py::arg("y0"), py::arg("t_final"), py::arg("u") = py::none(),
            "Runs from the first p outputs y0 (M, p, q): a Trajectory with u and y")
        // the GO model and the reachable outputs
        .def(
            "compute_go",
            [](const LinearARX &s, int64_t steps, const py::object &y0, const py::object &u) {
                return go_dict(
                    s.compute_go(steps, optional_array(y0, "y0"), optional_array(u, "u")));
            },
            py::arg("steps"), py::arg("y0") = py::none(), py::arg("u") = py::none(),
            "The GO matrices A, B, C, D and the nominal outputs y as a dict")
        .def(
            "reach",
            [](const LinearARX &s, const Zonotope &initial_set, double t_final,
               const std::optional<Zonotope> &input_set, const std::optional<Zonotope> &noise_set,
               const py::object &input) {
                return s.reach(discrete_problem(initial_set, input_set, std::nullopt, noise_set,
                                                input, t_final));
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
            py::arg("noise_set") = py::none(), py::arg("input") = py::none(),
            "The exact output sets from the window initial_set of the first p outputs")
        // identification, a static method
        .def_static(
            "identify",
            [](const Trajectory &T, const std::string &alg, int64_t order,
               std::optional<double> time_step, const py::kwargs &kwargs) {
                return LinearARX::identify(
                    T,
                    step_algorithm<alg::LinearIdentify>(alg, algorithm_options(kwargs), "identify"),
                    order, time_step);
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("order") = 2,
            py::arg("time_step") = py::none(),
            "identify(trajectories, alg='dmd' or 'opt', order=2, time_step=None, "
            "max_iterations=100): the model fit to the outputs");
    // the nonlinear ARX model
    py::class_<NonlinearARX>(m, "NonlinearARX",
                             "The nonlinear ARX model y(k) = f(y(k-p..k-1), u(k-p..k)).")
        .def(
            py::init([](const py::function &f, int64_t outputs, int64_t inputs, int64_t order,
                        double time_step) {
                // f(y, u) on the window and the inputs, oldest first
                return NonlinearARX(
                    [f](const std::vector<Expr> &y, const std::vector<Expr> &u) {
                        return f(y, u).cast<std::vector<Expr>>();
                    },
                    outputs, inputs, order, time_step);
            }),
            py::arg("f"), py::arg("outputs"), py::arg("inputs"), py::arg("order"),
            py::arg("time_step"),
            "f(y, u): y the window of the p past outputs, u the p + 1 latest inputs (oldest first)")
        .def_property_readonly("time_step", &NonlinearARX::time_step, "the sampling time")
        .def_property_readonly("order", &NonlinearARX::order, "the order p")
        .def_property_readonly("output_dim", &NonlinearARX::output_dim, "the outputs q")
        .def_property_readonly("input_dim", &NonlinearARX::input_dim, "the inputs m")
        .def_property_readonly("dim", &NonlinearARX::dim, "p q, the window of outputs")
        // the equation at points, runs and the GO model
        .def(
            "next_output",
            [](const NonlinearARX &s, const py::object &window, const py::object &inputs) {
                return values(
                    s.next_output(point_of(window, "window"), optional_array(inputs, "inputs")));
            },
            py::arg("window"), py::arg("inputs") = py::none(),
            "f at the rows of windows (N, p q) and inputs (N, (p + 1) m)")
        // runs from the first outputs
        .def(
            "simulate",
            [](const NonlinearARX &s, const py::object &y0, double t_final, const py::object &u) {
                return s.simulate(point_of(y0, "y0"), t_final, optional_array(u, "u"));
            },
            py::arg("y0"), py::arg("t_final"), py::arg("u") = py::none(),
            "Runs from the first p outputs y0 (M, p, q): a Trajectory with u and y")
        .def(
            "compute_go",
            [](const NonlinearARX &s, int64_t steps, const py::object &y0, const py::object &u) {
                return go_dict(s.compute_go(steps, point_of(y0, "y0"), optional_array(u, "u")));
            },
            py::arg("steps"), py::arg("y0"), py::arg("u") = py::none(),
            "The GO matrices of the model linearized along the run, with E and F, as a dict")
        // the reachable outputs and the state-space form
        .def(
            "reach",
            [](const NonlinearARX &s, const Zonotope &initial_set, double t_final,
               const std::optional<Zonotope> &input_set, const py::object &input,
               const py::kwargs &kwargs) {
                return s.reach(
                    discrete_problem(initial_set, input_set, std::nullopt, std::nullopt, input,
                                     t_final),
                    std::get<alg::DiscreteLinearization>(step_algorithm<alg::DiscreteReach>(
                        "linearization", algorithm_options(kwargs), "reach")));
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("input_set") = py::none(),
            py::arg("input") = py::none(),
            "The output sets from the window initial_set (options of NonlinearSysDT.post)")
        .def("nonlinear_sys_dt", &NonlinearARX::nonlinear_sys_dt,
             "The model as a NonlinearSysDT of the window and the p + 1 latest inputs")
        // identification, a static method
        .def_static(
            "identify",
            [](const Trajectory &T, const std::string &alg, int64_t order, const std::string &basis,
               bool input_affine, const py::object &phi, std::optional<double> time_step,
               const py::kwargs &kwargs) {
                return NonlinearARX::identify(T,
                                              step_algorithm<alg::NonlinearIdentify>(
                                                  alg, algorithm_options(kwargs), "identify"),
                                              order, identify_basis(basis, input_affine, phi),
                                              time_step);
            },
            py::arg("trajectories"), py::arg("alg") = "dmd", py::arg("order") = 2,
            py::arg("basis") = "trig", py::arg("input_affine") = true, py::arg("phi") = py::none(),
            py::arg("time_step") = py::none(),
            "identify(trajectories, alg, order=2, basis='trig', input_affine=True, phi=None, "
            "time_step=None, options): y(k) = Theta phi(window, inputs)");
    // conformance of the ARX models and of the nonlinear discrete-time system
    auto linear_arx = py::reinterpret_borrow<py::class_<LinearARX>>(py::type::of<LinearARX>());
    def_conform(linear_arx, "conform(test_suite, initial_set (the window), input_set, noise_set, "
                            "options of LinearSysDT.conform): the conformant sets");
    // the check of the sets of a problem
    linear_arx.def(
        "isconform",
        [](const LinearARX &s, const Trajectory &test_suite, const Zonotope &initial_set,
           const std::optional<Zonotope> &input_set, const std::optional<Zonotope> &noise_set,
           double t_final, Tol tol) {
            return s.isconform(test_suite,
                               discrete_problem(initial_set, input_set, std::nullopt, noise_set,
                                                py::none(), t_final),
                               tol);
        },
        py::arg("test_suite"), py::arg("initial_set"), py::arg("input_set") = py::none(),
        py::arg("noise_set") = py::none(), py::arg("t_final") = 0.0, py::arg("tol") = py::none(),
        "Whether every measured output lies in its reachable set (a ConformCheck)");
    // the nonlinear ARX model and the nonlinear discrete-time system
    auto nonlinear_arx =
        py::reinterpret_borrow<py::class_<NonlinearARX>>(py::type::of<NonlinearARX>());
    def_conform(nonlinear_arx, "conform(test_suite, initial_set (the window), input_set, "
                               "noise_set, options): the conformant sets of the linearizations");
    auto nonlinear_dt =
        py::reinterpret_borrow<py::class_<NonlinearSysDT>>(py::type::of<NonlinearSysDT>());
    nonlinear_dt.def(
        "compute_go",
        [](const NonlinearSysDT &s, int64_t steps, const py::object &x0, const py::object &u) {
            return go_dict(s.compute_go(steps, point_of(x0, "x0"), optional_array(u, "u")));
        },
        py::arg("steps"), py::arg("x0"), py::arg("u") = py::none(),
        "The GO matrices of the system linearized along the run from x0, as a dict");
    def_conform(nonlinear_dt, "conform(test_suite, initial_set, input_set, disturbance_set, "
                              "noise_set, options): the conformant sets of the linearizations");
    // the ARX model of a state-space system
    auto linear = py::reinterpret_borrow<py::class_<LinearSysDT>>(py::type::of<LinearSysDT>());
    linear.def("linear_arx", &LinearSysDT::linear_arx, py::arg("method") = "observer",
               "The equivalent LinearARX of the input [u; w; v]: 'observer' or 'cayley_hamilton'");
}

/// The differential-algebraic systems: f(x, y, u) and g(x, y, u) as symbolic expressions.
void bind_nonlin_das_sys(py::module_ &m) {
    py::class_<DaeReachSet>(m, "DaeReachSet",
                            "The reachable sets of a differential-algebraic system.")
        .def_readonly("time_step", &DaeReachSet::time_step, "the step between the sets")
        .def_readonly("time_interval", &DaeReachSet::time_interval, "the states over each step")
        .def_readonly("time_point", &DaeReachSet::time_point, "the states at each step time")
        .def_readonly("algebraic", &DaeReachSet::algebraic,
                      "the algebraic variables over each step");
    py::class_<NonlinDASys>(m, "NonlinDASys",
                            "The system x' = f(x, y, u), 0 = g(x, y, u), index 1.")
        .def(py::init([](const py::function &f, const py::function &g, int64_t dim, int64_t inputs,
                         int64_t constraints) {
                 // f and g run once, here, on symbolic states, algebraic variables and inputs
                 const auto rows = [](const py::function &fn) {
                     return [fn](const std::vector<Expr> &x, const std::vector<Expr> &y,
                                 const std::vector<Expr> &u) {
                         return fn(x, y, u).cast<std::vector<Expr>>();
                     };
                 };
                 return NonlinDASys(rows(f), rows(g), dim, inputs, constraints);
             }),
             py::arg("f"), py::arg("g"), py::arg("dim"), py::arg("inputs") = 0,
             py::arg("constraints") = 1,
             // the sizes and the Newton solvers follow
             "f(x, y, u) and g(x, y, u) return the dim and constraints components of the equations")
        // the sizes and the Newton solvers
        .def_property_readonly("dim", &NonlinDASys::dim, "The number of states n")
        .def_property_readonly("input_dim", &NonlinDASys::input_dim, "The number of inputs m")
        .def_property_readonly("constraint_dim", &NonlinDASys::constraint_dim,
                               "The number of algebraic variables")
        .def(
            "consistent_initial_state",
            [](const NonlinDASys &sys, const py::object &x0, const py::object &y0,
               const py::object &u0) {
                return values(sys.consistent_initial_state(point_of(x0, "x0"), point_of(y0, "y0"),
                                                           point_of(u0, "u0")));
            },
            py::arg("x0"), py::arg("y0"), py::arg("u0") = py::list(),
            "The algebraic variables with g(x0, y, u0) = 0 by Newton's method from y0")
        .def(
            "steady_state",
            [](const NonlinDASys &sys, const py::object &x0, const py::object &y0,
               const py::object &u0) {
                // the state and y as a pair of vectors
                const auto [x, y] =
                    sys.steady_state(point_of(x0, "x0"), point_of(y0, "y0"), point_of(u0, "u0"));
                return py::make_tuple(values(x), values(y));
            },
            py::arg("x0"), py::arg("y0"), py::arg("u0") = py::list(),
            // the steady state returns the state and the algebraic variables
            "The state and the algebraic variables with f = 0 and g = 0 at the input u0")
        // reach and simulate
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                // the problem and the algorithm from the keywords
                const NonlinDASys &sys = py::cast<const NonlinDASys &>(self);
                return run_with_kwargs<DaeReachProblem, alg::DaeReach>(
                    self, "reach", args, kwargs, {},
                    [&](const DaeReachProblem &p, const alg::DaeReach &a) {
                        return py::cast(sys.reach(p, a));
                    });
            },
            "reach(initial_set=X0, input_set=U, u_trans=u (m, steps), y0_guess=y0, t_start=0, "
            "t_final=T, time_step=dt, taylor_terms=4, zonotope_order=50, error_order=3, "
            "max_error_x, max_error_y): the reachable sets")
        .def(
            "simulate",
            [](const NonlinDASys &sys, const py::object &x0, const py::object &y_guess,
               double t_final, double time_step, const py::object &u, double max_step) {
                // the Runge-Kutta samples of x and y
                const DaeTrajectory T = sys.simulate(
                    point_of(x0, "x0"), point_of(y_guess, "y_guess"), point_of(u, "u"), t_final,
                    alg::RungeKutta4{.time_step = time_step, .max_step = max_step});
                return py::make_tuple(matrix(T.x), matrix(T.y));
            },
            py::arg("x0"), py::arg("y_guess"), py::arg("t_final"), py::arg("time_step"),
            py::arg("u") = py::list(), py::arg("max_step") = 1e-3,
            "The states (steps + 1, n) and the algebraic variables (steps + 1, p) of a trajectory");
}

/// The activation of a name: identity, relu, sigmoid, tanh, square, sign, exp, reciprocal,
/// product, floor, cube, inverse, sin, cos, softplus, root, inv_sqrt_root or group_sort.
Activation activation_of(const std::string &name) {
    if (name == "identity") return Activation::identity;
    if (name == "relu") return Activation::relu;
    if (name == "sigmoid") return Activation::sigmoid;
    if (name == "tanh") return Activation::tanh;
    if (name == "square") return Activation::square;
    if (name == "sign") return Activation::sign;
    if (name == "exp") return Activation::exp;
    if (name == "reciprocal") return Activation::reciprocal;
    if (name == "product") return Activation::product;
    if (name == "floor") return Activation::floor;
    if (name == "cube") return Activation::cube;
    if (name == "inverse") return Activation::inverse;
    if (name == "sin") return Activation::sin;
    if (name == "cos") return Activation::cos;
    // the layers of this port beyond VNN-COMP's
    if (name == "softplus") return Activation::softplus;
    if (name == "root") return Activation::root;
    if (name == "inv_sqrt_root") return Activation::inv_sqrt_root;
    if (name == "group_sort") return Activation::group_sort;
    CORA_FAIL(Error::wrong_value,
              "NeuralNetwork: the activation must be identity, relu, sigmoid, "
              "tanh, square, sign, exp, reciprocal, product, floor, cube, "
              "inverse, sin, cos, softplus, root, inv_sqrt_root or group_sort, got " +
                  name);
}

/// The error of the regression line from its name.
RegressionError regression_error_of(const std::string &name) {
    if (name != "extremum" && name != "bracket")
        CORA_FAIL(Error::wrong_value,
                  "regression_error must be 'extremum' or 'bracket', got " + name);
    return name == "extremum" ? RegressionError::extremum : RegressionError::bracket;
}

/// The method of the polynomial over an activation from its name.
PolyMethod poly_method_of(const std::string &name) {
    static const std::vector<std::pair<std::string, PolyMethod>> methods{
        {"singh", PolyMethod::singh},
        {"regression", PolyMethod::regression},
        {"ridgeregression", PolyMethod::ridge_regression},
        {"bernstein", PolyMethod::bernstein},
        {"taylor", PolyMethod::taylor},
        {"bounds", PolyMethod::bounds},
        {"throw-catch", PolyMethod::throw_catch}};
    for (const auto &[key, method] : methods)
        if (key == name) return method;
    CORA_FAIL(Error::wrong_value,
              "poly_method must be 'singh', 'regression', 'ridgeregression', 'bernstein', "
              "'taylor', 'bounds' or 'throw-catch', got " +
                  name);
}

/// The orders per layer of a list: an int, a list of ints (one per neuron), or None per layer.
std::vector<std::vector<int>> nn_orders_of(const py::object &orders) {
    std::vector<std::vector<int>> out;
    if (orders.is_none()) return out;
    for (const py::handle layer : orders) {
        if (layer.is_none())
            out.emplace_back();
        else if (py::isinstance<py::int_>(layer))
            out.push_back({py::cast<int>(layer)});
        else
            out.push_back(py::cast<std::vector<int>>(layer));
    }
    return out;
}

/// The options of the network's evaluation from keyword arguments.
NnOptions nn_options_of(const py::kwargs &kwargs) {
    NnOptions options;
    // a keyword that is given and not None sets its field
    const auto read = [&](const char *key, auto &field) {
        if (kwargs.contains(key) && !kwargs[key].is_none())
            field = py::cast<std::decay_t<decltype(field)>>(kwargs[key]);
    };
    read("add_approx_error_to_gi", options.add_approx_error_to_gi);
    read("num_generators", options.num_generators);
    read("max_gens_post", options.max_gens_post);
    read("do_pre_order_reduction", options.do_pre_order_reduction);
    read("use_approx_error", options.use_approx_error);
    read("bound_approx", options.bound_approx);
    if (kwargs.contains("remove_gi") && !kwargs["remove_gi"].is_none())
        options.remove_gi = py::cast<bool>(kwargs["remove_gi"]);
    if (kwargs.contains("poly_method"))
        options.poly_method = poly_method_of(py::cast<std::string>(kwargs["poly_method"]));
    if (kwargs.contains("regression_error"))
        options.regression_error =
            regression_error_of(py::cast<std::string>(kwargs["regression_error"]));
    if (kwargs.contains("orders")) options.orders = nn_orders_of(kwargs["orders"]);
    return options;
}

/// The options of the plant's alg "lin" and of the network from keyword arguments.
ClosedLoopOptions closed_loop_options(const py::kwargs &kwargs) {
    ClosedLoopOptions options;
    options.plant.time_step = py::cast<double>(required(kwargs, "time_step", "reach"));
    const auto read = [&](const char *key, auto &field) {
        if (kwargs.contains(key)) field = py::cast<std::decay_t<decltype(field)>>(kwargs[key]);
    };
    read("taylor_terms", options.plant.taylor_terms);
    read("zonotope_order", options.plant.zonotope_order);
    read("tensor_order", options.plant.tensor_order);
    read("error_order", options.plant.error_order);
    read("intermediate_order", options.plant.intermediate_order);
    read("add_approx_error_to_gi", options.nn.add_approx_error_to_gi);
    if (kwargs.contains("poly_method"))
        options.nn.poly_method = poly_method_of(py::cast<std::string>(kwargs["poly_method"]));
    if (kwargs.contains("regression_error"))
        options.nn.regression_error =
            regression_error_of(py::cast<std::string>(kwargs["regression_error"]));
    return options;
}

/// The specification of keyword arguments: spec and the optional spec_time = (t0, t1).
std::optional<TimedSpecification> timed_specification(const py::kwargs &kwargs) {
    if (!kwargs.contains("spec") || kwargs["spec"].is_none()) return std::nullopt;
    TimedSpecification out{py::cast<Specification>(kwargs["spec"])};
    if (kwargs.contains("spec_time") && !kwargs["spec_time"].is_none()) {
        const auto t = py::cast<std::array<double, 2>>(kwargs["spec_time"]);
        out.time = std::make_pair(t[0], t[1]);
    }
    return out;
}

/// The specifications of keyword arguments: specs, a list of Specification or of (Specification,
/// (t0, t1)) pairs that must all hold (CORA's add(spec1, spec2)), or the one of spec.
TimedSpecifications timed_specifications(const py::kwargs &kwargs) {
    TimedSpecifications out;
    if (kwargs.contains("specs") && !kwargs["specs"].is_none()) {
        for (const py::handle item : kwargs["specs"]) {
            // a pair (specification, (t0, t1)) or a specification for all times
            if (py::isinstance<py::tuple>(item)) {
                const py::tuple pair = item.cast<py::tuple>();
                TimedSpecification one{py::cast<Specification>(pair[0])};
                if (pair.size() > 1 && !pair[1].is_none()) {
                    const auto t = py::cast<std::array<double, 2>>(pair[1]);
                    one.time = std::make_pair(t[0], t[1]);
                }
                out.push_back(one);
            } else {
                out.push_back(TimedSpecification{py::cast<Specification>(item)});
            }
        }
    } else if (const auto one = timed_specification(kwargs)) {
        out.push_back(*one);
    }
    return out;
}

/// The sets of a closed-loop reach as a dict.
template <class S>
py::dict closed_loop_dict(const ClosedLoopReach<S> &R) {
    // the sets and times as lists, the state of the run as flags
    py::dict out;
    out["time_interval"] = py::cast(R.time_interval);
    out["time_point"] = py::cast(R.time_point);
    out["time"] = py::cast(R.time);
    out["completed"] = R.completed;
    out["violated"] = R.violated;
    out["exploded"] = R.exploded;
    return out;
}

NeuralNetwork::Layer aux_nn_map(const py::object &layer);

/// A layer of the NeuralNetwork constructor: a pair (W, b), or a dict of a conv2d, a gather or a
/// dense map ('W'), with its graph keys: 'source' and 'residuals' [{'source', 'map' (or None)}].
NeuralNetwork::Layer aux_nn_layer(const py::object &layer) {
    NeuralNetwork::Layer out = aux_nn_map(layer);
    if (!py::isinstance<py::dict>(layer)) return out;
    const py::dict d = layer.cast<py::dict>();
    if (d.contains("source") && !d["source"].is_none()) out.source = d["source"].cast<int64_t>();
    if (d.contains("residuals"))
        for (const py::handle r : d["residuals"]) {
            const py::dict rd = r.cast<py::dict>();
            NeuralNetwork::Residual res{rd["source"].cast<int64_t>(), nullptr};
            if (rd.contains("map") && !rd["map"].is_none())
                res.map = std::make_shared<NeuralNetwork::Layer>(aux_nn_map(rd["map"]));
            out.residuals.push_back(res);
        }
    return out;
}

/// The linear map of a layer: a pair (W, b), or a dict of a conv2d, a gather or a matrix ('W').
NeuralNetwork::Layer aux_nn_map(const py::object &layer) {
    if (!py::isinstance<py::dict>(layer)) {
        const auto [W, b] = layer.cast<std::pair<py::object, py::object>>();
        return {tensor_of(W, "the weights"), point_of(b, "the bias")};
    }
    const py::dict d = layer.cast<py::dict>();
    // CORA's linear layers by name
    const auto vec = [&](const char *key) { return point_of(d[key], key); };
    if (d.contains("identity"))
        return NeuralNetwork::Layer::identity(d["identity"].cast<int64_t>());
    // scale .* x + offset
    if (d.contains("elementwise_affine"))
        return NeuralNetwork::Layer::elementwise_affine(
            point_of(d["elementwise_affine"], "the scale"), vec("offset"),
            d["inputs"].cast<int64_t>());
    if (d.contains("batch_norm"))
        return NeuralNetwork::Layer::batch_norm(
            point_of(d["batch_norm"], "the scale"), vec("offset"), vec("mean"), vec("var"),
            d["input"].cast<std::vector<int64_t>>(),
            d.contains("epsilon") ? d["epsilon"].cast<double>() : numerics::kBatchNormEpsilon);
    // the mean over each pool window
    if (d.contains("avg_pool2d"))
        return NeuralNetwork::Layer::avg_pool2d(
            d["avg_pool2d"].cast<std::array<int64_t, 2>>(), d["input"].cast<std::vector<int64_t>>(),
            d.contains("stride") ? d["stride"].cast<std::array<int64_t, 2>>()
                                 : std::array<int64_t, 2>{0, 0},
            d.contains("pads") ? d["pads"].cast<std::array<int64_t, 4>>()
                               : std::array<int64_t, 4>{0, 0, 0, 0});
    // the rows of W scaled down to the absolute sum lambda
    if (d.contains("lip_constr_linear"))
        return NeuralNetwork::Layer::lip_constr_linear(
            tensor_of(d["lip_constr_linear"], "the weights"), vec("bias"),
            d.contains("lambda") ? d["lambda"].cast<double>() : 1.0);
    const Tensor bias = point_of(d["bias"], "the bias");
    if (d.contains("W")) return {tensor_of(d["W"], "the weights"), bias};
    if (d.contains("gather"))
        return NeuralNetwork::Layer::gather(
            d["gather"].cast<std::vector<int64_t>>(), d["inputs"].cast<int64_t>(), bias,
            d.contains("scale") && !d["scale"].is_none() ? point_of(d["scale"], "the scale")
                                                         : Tensor());
    // a convolution with ONNX's attributes
    NeuralNetwork::Conv2d spec;
    if (d.contains("stride")) spec.stride = d["stride"].cast<std::array<int64_t, 2>>();
    if (d.contains("dilation")) spec.dilation = d["dilation"].cast<std::array<int64_t, 2>>();
    if (d.contains("pads")) spec.pads = d["pads"].cast<std::array<int64_t, 4>>();
    if (d.contains("groups")) spec.groups = d["groups"].cast<int64_t>();
    if (d.contains("conv_transpose2d"))
        return NeuralNetwork::Layer::conv_transpose2d(
            tensor_of(d["conv_transpose2d"], "the kernel"), bias,
            d["output"].cast<std::vector<int64_t>>(), spec);
    return NeuralNetwork::Layer::conv2d(tensor_of(d["conv2d"], "the kernel"), bias,
                                        d["input"].cast<std::vector<int64_t>>(), spec);
}

void bind_neural_network(py::module_ &m) {
    // the network as a discrete-time system, then the network itself
    py::class_<NetworkSystemDT>(m, "NetworkSystemDT",
                                "A network as a discrete-time system (CORA's nonlinearSysDT).")
        .def_property_readonly("num_states", &NetworkSystemDT::num_states, "The state dimension")
        .def_property_readonly("num_inputs", &NetworkSystemDT::num_inputs,
                               "The number of offsets u: one per neuron of every layer")
        .def_property_readonly("num_outputs", &NetworkSystemDT::num_outputs, "The outputs")
        // the state, the output and the Jacobians
        .def(
            "next_state",
            [](const NetworkSystemDT &sys, const py::object &x, const py::object &u) {
                return values(sys.next_state(point_of(x, "x"), point_of(u, "u")));
            },
            py::arg("x"), py::arg("u"), "The next state: x")
        .def(
            "output",
            [](const NetworkSystemDT &sys, const py::object &x, const py::object &u) {
                return values(sys.output(point_of(x, "x"), point_of(u, "u")));
            },
            py::arg("x"), py::arg("u"), "The output y = f(x, u)")
        // C and D
        .def(
            "output_jacobian_x",
            [](const NetworkSystemDT &sys, const py::object &x) {
                return matrix(sys.output_jacobian_x(point_of(x, "x")));
            },
            py::arg("x"), "C = dy / dx")
        .def(
            "output_jacobian_u",
            [](const NetworkSystemDT &sys, const py::object &x, const py::object &u) {
                return matrix(sys.output_jacobian_u(point_of(x, "x"), point_of(u, "u")));
            },
            py::arg("x"), py::arg("u"), "D = dy / du");
    // the network: layers, activations, and the evaluation on points and sets
    py::class_<NeuralNetwork>(m, "NeuralNetwork",
                              "Affine layers with an activation after each (a ReLU after each "
                              "but the last by default).")
        .def(py::init([](const std::vector<py::object> &layers,
                         const std::optional<std::vector<std::string>> &activations) {
                 std::vector<NeuralNetwork::Layer> out;
                 out.reserve(layers.size());
                 for (const py::object &layer : layers) out.push_back(aux_nn_layer(layer));
                 if (!activations) return NeuralNetwork(out);
                 // one activation per layer
                 std::vector<Activation> acts;
                 for (const std::string &name : *activations) acts.push_back(activation_of(name));
                 return NeuralNetwork(out, acts);
             }),
             py::arg("layers"), py::arg("activations") = py::none(),
             "the layers as (W (out, in), b (out,)) pairs, first to last, or dicts {'conv2d': "
             "kernel, 'bias', 'input': (C, H, W), 'stride', 'dilation', 'pads', 'groups'} and "
             "{'gather': index, 'inputs', 'bias', optional 'scale'} or {'W', 'bias'} or CORA's "
             "linear layers {'identity': n}, {'elementwise_affine': scale, 'offset', 'inputs'}, "
             "{'batch_norm': scale, 'offset', 'mean', 'var', 'input', 'epsilon'}, {'avg_pool2d': "
             "(ph, pw), 'input', 'stride', 'pads'}, {'lip_constr_linear': W, 'bias', 'lambda'}, "
             "each with "
             "the optional graph keys "
             "'source' (the layer it reads, -1 the input) and 'residuals' ([{'source', 'map': a "
             "layer or None for the identity}], added), and optionally the activation of each: "
             "'identity', 'relu', 'sigmoid', 'tanh', 'square', 'sign', 'exp', 'reciprocal' or "
             "'product' (the halves' products, then zeros; for verify)")
        .def_property_readonly("input_dim", &NeuralNetwork::input_dim, "The number of inputs")
        // the counts of neurons and parameters
        .def("num_neurons", &NeuralNetwork::num_neurons,
             "The number of neurons in front of each layer and after the last (CORA's "
             "getNumNeurons)")
        .def("num_params", &NeuralNetwork::num_params,
             "The entries of all weights and biases of a dense network (CORA's getNumParams)")
        .def_property_readonly("output_dim", &NeuralNetwork::output_dim, "The number of outputs")
        // the outputs at points, the enclosure of the outputs over a set, and the pairs
        .def(
            "evaluate",
            [](const NeuralNetwork &nn, const py::object &x,
               const py::kwargs &kwargs) -> py::object {
                if (py::isinstance<Zonotope>(x))
                    return py::cast(nn.evaluate(py::cast<Zonotope>(x), nn_options_of(kwargs)));
                if (py::isinstance<PolyZonotope>(x))
                    return py::cast(nn.evaluate(py::cast<PolyZonotope>(x), nn_options_of(kwargs)));
                if (py::isinstance<ConZonotope>(x))
                    return py::cast(
                        nn.evaluate_con_zonotope(py::cast<ConZonotope>(x), nn_options_of(kwargs)));
                // the points one per row (N, in), or one point (in)
                const Tensor points = point_of(x, "the points");
                if (points.ndim() == 1)
                    return values(nn.evaluate(points.expand_dims(0)).squeeze(0));
                return matrix(nn.evaluate(points));
            },
            py::arg("x"),
            "The outputs at a point (in,) or at the rows of (N, in); for a zonotope or polynomial "
            "zonotope, a set that contains the outputs of every point. Keywords: poly_method "
            "('singh', 'regression', and for a polynomial zonotope 'ridgeregression', "
            "'bernstein', 'taylor', 'bounds', 'throw-catch'), regression_error ('extremum' or "
            "'bracket'), add_approx_error_to_gi, and for a polynomial zonotope orders (per layer: "
            "None, an int, or a list with one int per neuron), num_generators, max_gens_post, "
            "do_pre_order_reduction, remove_gi, use_approx_error; for a constrained zonotope "
            "(identity and ReLU layers) bound_approx")
        // the network on Taylor models
        .def(
            "evaluate_taylm",
            [](const NeuralNetwork &nn, const std::vector<Taylm> &x, const py::kwargs &kwargs) {
                return nn.evaluate_taylm(x, nn_options_of(kwargs));
            },
            py::arg("x"),
            "CORA's evaluateTaylm: the outputs of the network on one Taylor model per input. "
            "Keywords: poly_method ('singh', 'regression'), orders (per layer)")
        // the Jacobian at a point
        .def(
            "sensitivity",
            [](const NeuralNetwork &nn, const py::object &x) {
                const Tensor point = tensor_of(x, "the point");
                return matrix(nn.sensitivity(point.reshape({point.numel()})));
            },
            py::arg("x"), "The Jacobian (out, in) of the network at the point x (in,)")
        .def("nonlinear_sys_dt", &NeuralNetwork::nonlinear_sys_dt,
             "CORA's nonlinearSysDT: the network as a discrete-time system (state x, output "
             "y = f(x, u) with one offset per layer neuron)")
        // CORA's exp, softmax and max-pool layers, as the networks of their blocks
        .def_static(
            "exp_layer", [](int64_t n) { return NeuralNetwork(NeuralNetwork::exp_layer(n)); },
            py::arg("n"), "The network of CORA's nnExpLayer on n values")
        .def_static(
            "softmax_layer",
            [](int64_t n) { return NeuralNetwork(NeuralNetwork::softmax_layer(n)); }, py::arg("n"),
            "The network of CORA's nnSoftmaxLayer on n values: 1 / sum_j exp(x_j - x_i), two "
            "layers")
        .def_static(
            "max_pool2d_layer",
            [](const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
               const std::array<int64_t, 2> &stride) {
                return NeuralNetwork(NeuralNetwork::max_pool2d_layer(pool, input, stride));
            },
            py::arg("pool"), py::arg("input"), py::arg("stride") = std::array<int64_t, 2>{0, 0},
            "The network of CORA's nnMaxPool2DLayer on the input (C, H, W): max(a, b) = b + "
            "relu(a - b) over each window, round by round")
        // CORA's softplus, root, inverse square root, group sort and composite layers
        .def_static(
            "softplus_layer",
            [](int64_t n, double sharpness) {
                return NeuralNetwork(NeuralNetwork::softplus_layer(n, sharpness));
            },
            py::arg("n"), py::arg("sharpness") = 1.0,
            "The network of CORA's nnSoftPlusLayer: log(1 + e^(k x)) / k on n values")
        // root and inverse square root
        .def_static(
            "root_layer", [](int64_t n) { return NeuralNetwork(NeuralNetwork::root_layer(n)); },
            py::arg("n"), "The network of CORA's nnRootLayer: sqrt(x) on n values (x >= 0)")
        .def_static(
            "inv_sqrt_root_layer",
            [](int64_t n) { return NeuralNetwork(NeuralNetwork::inv_sqrt_root_layer(n)); },
            py::arg("n"), "The network of CORA's nnInvSqrtRootLayer: x^(-1/2) on n values (x > 0)")
        // group sort
        .def_static(
            "group_sort_layer",
            [](int64_t n, int64_t group_size) {
                return NeuralNetwork(NeuralNetwork::group_sort_layer(n, group_size));
            },
            py::arg("n"), py::arg("group_size") = 2,
            "The network of CORA's nnGroupSortLayer: groups of consecutive neurons sorted "
            "ascending (points and backprop only)")
        .def_static(
            "composite_layer",
            // the branches, the aggregation, and the shapes of the outputs
            [](const std::vector<py::object> &branches, const std::string &aggregation,
               int64_t input_size, const std::vector<std::vector<int64_t>> &output_shapes,
               int64_t concat_dim) {
                // a branch is a network (its layers read the input first) or None (the input)
                std::vector<NeuralNetwork::Block> blocks;
                for (const py::object &b : branches) {
                    // None is the input itself
                    if (b.is_none()) {
                        blocks.emplace_back();
                        continue;
                    }
                    // its layers read the input, and the aggregation reads their last
                    const NeuralNetwork &nn = py::cast<const NeuralNetwork &>(b);
                    blocks.push_back({nn.layers(), nn.activations()});
                }
                // the aggregation by name
                if (aggregation != "add" && aggregation != "concat")
                    CORA_FAIL(Error::wrong_value,
                              "aggregation must be 'add' or 'concat', got " + aggregation);
                // the layers of all branches and the aggregation
                return NeuralNetwork(NeuralNetwork::composite_layer(
                    blocks, aggregation == "add" ? Aggregation::add : Aggregation::concat,
                    input_size, output_shapes, concat_dim));
            },
            // the arguments of the factory
            py::arg("branches"), py::arg("aggregation"), py::arg("input_size"),
            py::arg("output_shapes") = std::vector<std::vector<int64_t>>{},
            py::arg("concat_dim") = 0,
            // the docstring
            "The network of CORA's nnCompositeLayer: the branches (networks, or None for the "
            "input itself) on the same input, their outputs added or concatenated")
        // the generator reduction of a batch
        .def_static(
            "reduce_generators",
            [](const py::object &c, const py::object &G, int64_t max_gens) {
                const ZonotopeBatch R = NeuralNetwork::reduce_generators(
                    {point_of(c, "the centers"), tensor_of(G, "G"), Tensor()}, max_gens);
                return py::make_tuple(matrix(R.c), matrix(R.G));
            },
            py::arg("c"), py::arg("G"), py::arg("max_gens"),
            "CORA's generator reduction layer on a batch: (c, G) with max_gens generators; the "
            "shortest stay, the others become a box")
        // the buckets of an activation
        .def_static(
            "merge_buckets",
            [](const std::string &activation) {
                return NeuralNetwork::merge_buckets(activation_of(activation));
            },
            py::arg("activation"), "CORA's getMergeBuckets: the finite limits of the activation")
        .def_static(
            "find_region_polys",
            [](const std::string &activation, double tol, int order, double l_max, double u_max,
               const std::vector<double> &p_start, double d_start, const std::vector<double> &p_end,
               double d_end) {
                // the regions as dicts, from -inf to inf
                py::list out;
                for (const RegionPoly &r :
                     NeuralNetwork::find_region_polys(activation_of(activation), tol, order, l_max,
                                                      u_max, p_start, d_start, p_end, d_end)) {
                    py::dict d;
                    d["l"] = r.l;
                    d["u"] = r.u;
                    d["p"] = r.p;
                    d["d"] = r.d;
                    out.append(d);
                }
                return out;
            },
            py::arg("activation"), py::arg("tol"), py::arg("order"), py::arg("l_max"),
            py::arg("u_max"), py::arg("p_start"), py::arg("d_start"), py::arg("p_end"),
            py::arg("d_end"),
            "CORA's findRegionPolys: regions (dicts l, u, p, d) of the real line with a polynomial "
            "(highest power first) of error d below tol each")
        .def(
            "compute_reduced_network",
            // the options by name
            [](const NeuralNetwork &nn, const Zonotope &X, bool dynamic_buckets,
               const std::optional<std::vector<double>> &bucket_tol, bool input_compression,
               const std::vector<double> &reduction_rate, int min_searches, uint64_t seed) {
                ReduceOptions o;
                o.dynamic_buckets = dynamic_buckets;
                if (bucket_tol) o.bucket_tol = *bucket_tol;
                o.input_compression = input_compression;
                o.reduction_rate = reduction_rate;
                o.min_searches = min_searches;
                o.seed = seed;
                // the reduction, and its parts as a dict
                const ReducedNetwork R = nn.compute_reduced_network(X, o);
                // the error interval and the mask of the merged neurons per layer, or None
                const auto list = [](const std::vector<Tensor> &ts) {
                    py::list out;
                    for (const Tensor &t : ts)
                        out.append(t.defined() ? py::object(values(t)) : py::none());
                    return out;
                };
                // the network, the error intervals, the merged neurons, the rates and the set
                py::dict d;
                d["network"] = py::cast(R.net);
                d["offset_center"] = list(R.offset_center);
                d["offset_radius"] = list(R.offset_radius);
                d["merged"] = list(R.merged);
                d["reduction_rate"] = R.reduction_rate;
                d["output"] = py::cast(R.output);
                return d;
            },
            py::arg("X"), py::arg("dynamic_buckets") = false, py::arg("bucket_tol") = py::none(),
            py::arg("input_compression") = false, py::arg("reduction_rate") = std::vector<double>{},
            py::arg("min_searches") = 10, py::arg("seed") = 1,
            "CORA's computeReducedNetwork of the normal form on a zonotope X: a dict with the "
            "reduced 'network', the error intervals 'offset_center' and 'offset_radius' and the "
            "'merged' neurons per layer (None where none), 'reduction_rate' and the 'output' set")
        // a batch of zonotopes through the network
        .def(
            "evaluate_zonotope_batch",
            [](const NeuralNetwork &nn, const py::object &c, const py::object &G,
               double num_approx_err, const std::string &poly_method,
               const std::string &approx_error_order) {
                // the options by name
                ZonotopeBatchOptions o;
                o.num_approx_err = num_approx_err;
                o.poly_method = poly_method;
                o.approx_error_order = approx_error_order;
                const ZonotopeBatch Y =
                    nn.evaluate_zonotope_batch(point_of(c, "the centers"), tensor_of(G, "G"), o);
                return py::make_tuple(matrix(Y.c), matrix(Y.G),
                                      Y.dr.defined() ? py::object(matrix(Y.dr)) : py::none());
            },
            py::arg("c"), py::arg("G"),
            py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
            py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
            "CORA's evaluateZonotopeBatch: the centers (B, n) and generators (B, q, n) of a batch "
            "of zonotopes through the network, as (c, G, dr); dr is None unless an error has no "
            "generator (num_approx_err)")
        // the gradient at points, and its bounds over a box
        .def(
            "backprop",
            [](const NeuralNetwork &nn, const py::object &x, const py::object &grad_out) {
                return matrix(
                    nn.backprop(point_of(x, "the points"), point_of(grad_out, "grad_out")));
            },
            py::arg("x"), py::arg("grad_out"),
            "CORA's backprop: the gradient (B, in) at the input for the gradient grad_out (B, out) "
            "at the output, at the points x (B, in)")
        .def(
            "backprop_interval_batch",
            [](const NeuralNetwork &nn, const py::object &l, const py::object &u,
               const py::object &gl, const py::object &gu) {
                const auto [lo, hi] = nn.backprop_interval_batch(
                    point_of(l, "l"), point_of(u, "u"), point_of(gl, "gl"), point_of(gu, "gu"));
                return py::make_tuple(matrix(lo), matrix(hi));
            },
            py::arg("l"), py::arg("u"), py::arg("gl"), py::arg("gu"),
            "CORA's backpropIntervalBatch: the bounds (gl, gu) of the input gradient over the box "
            "[l, u] from the bounds at the output")
        // the bounds of the activation layers, the order of the inputs and the normal form
        .def(
            "propagate_bounds",
            [](const NeuralNetwork &nn, const py::list &bounds, int64_t i) {
                // one (l, u) or None per layer
                std::vector<NnBounds> in;
                for (const py::handle h : bounds)
                    in.push_back(h.is_none() ? NnBounds{}
                                             : NnBounds{point_of(h.cast<py::tuple>()[0], "l"),
                                                        point_of(h.cast<py::tuple>()[1], "u")});
                // the bounds after, one pair or None per layer
                py::list out;
                for (const NnBounds &b : nn.propagate_bounds(in, i))
                    out.append(b.l.defined() ? py::object(py::make_tuple(values(b.l), values(b.u)))
                                             : py::none());
                return out;
            },
            py::arg("bounds"), py::arg("i"),
            "CORA's propagateBounds: the bounds per layer ((l, u) or None) after those of layer i "
            "went to the next activation layer")
        .def(
            "input_neuron_order",
            [](const NeuralNetwork &nn, const std::string &method, const py::object &x,
               const std::vector<int64_t> &input_size) {
                return nn.input_neuron_order(method, point_of(x, "x"), input_size);
            },
            py::arg("method"), py::arg("x"), py::arg("input_size") = std::vector<int64_t>{},
            "CORA's getInputNeuronOrder ('in-order', 'snake', 'sensitivity'; 0-based; "
            "input_size (C, H, W))")
        .def("normal_form", &NeuralNetwork::normal_form,
             "CORA's getNormalForm: the same function with the linear layers merged")
        // the explanation of a classification, and the attack it uses
        .def(
            "explain",
            [](const NeuralNetwork &nn, const py::object &x, int64_t label, double epsilon,
               const std::string &method, const std::string &feat_order_method,
               const std::vector<int64_t> &feat_order, const std::string &refine_method,
               const std::vector<int64_t> &input_size, const std::vector<double> &refine_steps,
               const std::string &bucket_type, double output_threshold, double timeout,
               uint64_t seed) {
                // the options by name
                ExplainOptions o;
                o.method = method;
                o.feat_order_method = feat_order_method;
                o.feat_order = feat_order;
                // the refinement, the threshold and the seed
                o.refine_method = refine_method;
                o.input_size = input_size;
                o.refine_steps = refine_steps;
                o.bucket_type = bucket_type;
                o.output_threshold = output_threshold;
                o.timeout = timeout;
                o.seed = seed;
                // the explanation as (freed, order, times)
                const Tensor point = point_of(x, "x");
                const Explanation e = nn.explain(point.reshape({point.numel()}), label, epsilon, o);
                return py::make_tuple(e.freed, e.feat_order, e.times);
            },
            // the arguments with CORA's defaults
            py::arg("x"), py::arg("label"), py::arg("epsilon"), py::arg("method") = "standard",
            py::arg("feat_order_method") = "sensitivity",
            py::arg("feat_order") = std::vector<int64_t>{}, py::arg("refine_method") = "all",
            py::arg("input_size") = std::vector<int64_t>{},
            py::arg("refine_steps") = std::vector<double>{}, py::arg("bucket_type") = "static",
            py::arg("output_threshold") = 0.0,
            py::arg("timeout") = std::numeric_limits<double>::infinity(), py::arg("seed") = 1,
            "CORA's explain: (freed features, order tried, seconds per feature) of the point x of "
            "class label (0-based) within epsilon; method 'standard' or 'abstract+refine'")
        .def(
            "compute_fgsm_attack",
            [](const NeuralNetwork &nn, const py::object &x, const py::object &t, double epsilon,
               const std::optional<py::object> &mask) {
                // the mask as a vector
                Tensor mask_vec;
                if (mask) mask_vec = point_of(*mask, "mask");
                return matrix(nn.compute_fgsm_attack(
                    point_of(x, "x"), point_of(t, "t"), epsilon,
                    mask_vec.defined() ? mask_vec.reshape({mask_vec.numel()}) : Tensor()));
            },
            py::arg("x"), py::arg("t"), py::arg("epsilon"), py::arg("mask") = py::none(),
            "CORA's computeFGSMAttack: the points x (B, in) moved by epsilon along the sign of the "
            "gradient of the loss with derivative softmax(y) - t (B, out); mask: 1 moves a feature")
        // the pairs (x, N(x)) of a set, the input rows kept
        .def(
            "evaluate_with_input",
            [](const NeuralNetwork &nn, const py::object &X,
               const py::kwargs &kwargs) -> py::object {
                if (py::isinstance<PolyZonotope>(X))
                    return py::cast(
                        nn.evaluate_with_input(py::cast<PolyZonotope>(X), nn_options_of(kwargs)));
                return py::cast(
                    nn.evaluate_with_input(py::cast<Zonotope>(X), nn_options_of(kwargs)));
            },
            py::arg("X"),
            "The set of the pairs (x, N(x)) of a zonotope or polynomial zonotope X (keywords as "
            "evaluate)")
        // the approximation errors of the activations, and one step of refine on the orders
        .def(
            "approx_errors",
            [](const NeuralNetwork &nn, const PolyZonotope &X, const py::kwargs &kwargs) {
                return nn.approx_errors(X, nn_options_of(kwargs));
            },
            py::arg("X"),
            "Per layer, the radius of the approximation error of each neuron when X goes through "
            "the network (CORA's refine_heu); empty for a layer without a nonlinear activation")
        // the copy, and the orders of the refinable layers
        .def(
            "__copy__", [](const NeuralNetwork &nn) { return nn; },
            "CORA's copyNeuralNetwork: an independent copy (a network is a value)")
        .def(
            "order_pattern",
            [](const NeuralNetwork &nn, const std::vector<std::vector<int>> &orders) {
                return nn.order_pattern(orders);
            },
            py::arg("orders") = std::vector<std::vector<int>>{},
            "CORA's getOrderPattern: the orders of the neurons of each refinable layer (orders: "
            "per layer none, one value or one per neuron); without orders, resetApproxOrder's")
        // a random dense network, the weights drawn again, and the weights cast
        .def_static(
            "random",
            [](int64_t inputs, int64_t outputs, int64_t layers, int64_t hidden,
               const std::string &activation, uint64_t seed) {
                RandomOptions o;
                o.inputs = inputs;
                o.outputs = outputs;
                o.layers = layers;
                o.hidden = hidden;
                o.activation = activation_of(activation);
                o.seed = seed;
                return NeuralNetwork::random(o);
            },
            py::arg("inputs") = 0, py::arg("outputs") = 0, py::arg("layers") = 0,
            py::arg("hidden") = 0, py::arg("activation") = "sigmoid", py::arg("seed") = 1,
            "CORA's generateRandom: a dense network of random layers (0: drawn as CORA draws it)")
        .def("init_weights", &NeuralNetwork::init_weights, py::arg("method") = "glorot",
             py::arg("seed") = 1, py::arg("layers") = std::vector<int64_t>{},
             "CORA's initWeights: the network with the dense layers' weights drawn again "
             "('glorot' or 'shi'), the biases 0; layers: 0-based, empty for all")
        // the weights in another dtype, and the gradients of a loss at batched zonotopes
        .def(
            "to",
            [](const NeuralNetwork &nn, const std::string &dtype, const std::string &device) {
                if (dtype != "float32" && dtype != "float64")
                    CORA_FAIL(Error::wrong_value, "to: dtype is 'float32' or 'float64'");
                return nn.to(dtype == "float32" ? DType::float32 : DType::float64, device);
            },
            py::arg("dtype"), py::arg("device") = "",
            "CORA's castWeights: the network with every weight in the dtype, on the device")
        // the gradients at the input sets of a loss at the output sets of a batch
        .def(
            "backprop_zonotope_batch",
            [](const NeuralNetwork &nn, const py::object &c, const py::object &G,
               const py::object &grad_c, const py::object &grad_gen,
               const std::optional<py::object> &grad_dr, double num_approx_err,
               const std::string &poly_method, const std::string &approx_error_order, bool exact) {
                // the options by name
                ZonotopeBatchOptions o;
                o.num_approx_err = num_approx_err;
                o.poly_method = poly_method;
                o.approx_error_order = approx_error_order;
                // the gradients at the input as (c, G)
                const ZonotopeBatch g = nn.backprop_zonotope_batch(
                    point_of(c, "the centers"), tensor_of(G, "G"), point_of(grad_c, "grad_c"),
                    tensor_of(grad_gen, "grad_gen"),
                    grad_dr ? point_of(*grad_dr, "grad_dr") : Tensor(), o, exact);
                return py::make_tuple(matrix(g.c), matrix(g.G));
            },
            // the arguments, then the documentation
            py::arg("c"), py::arg("G"), py::arg("grad_c"), py::arg("grad_gen"),
            py::arg("grad_dr") = py::none(),
            py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
            py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
            py::arg("exact") = false,
            "CORA's backpropZonotopeBatch: the gradients at the input sets (c, G) of a loss with "
            "the gradients grad_c (B, m), grad_gen (B, q + errors, m) and grad_dr (B, m) at the "
            "output of evaluate_zonotope_batch; exact: through the lines' bounds, else held")
        .def("refinable_layers", &NeuralNetwork::refinable_layers,
             "The indices of the layers with a nonlinear activation (CORA's getRefinableLayers)")
        .def(
            "refine",
            [](const NeuralNetwork &nn, const py::object &orders,
               const std::vector<std::vector<double>> &heuristic, int max_order,
               const std::string &type, const std::string &heuristic_name, double gamma) {
                // the type and the heuristic by name
                RefineOptions options{.max_order = max_order, .gamma = gamma};
                if (type != "all" && type != "layer" && type != "neuron")
                    CORA_FAIL(Error::wrong_value,
                              "refine: type must be 'all', 'layer' or 'neuron'");
                options.type = type == "all"     ? RefineType::all
                               : type == "layer" ? RefineType::layer
                                                 : RefineType::neuron;
                if (heuristic_name != "approx_error" && heuristic_name != "layer_bias" &&
                    heuristic_name != "all")
                    CORA_FAIL(Error::wrong_value,
                              "refine: heuristic must be 'approx_error', 'layer_bias' or 'all'");
                options.heuristic = heuristic_name == "approx_error" ? RefineHeuristic::approx_error
                                    : heuristic_name == "layer_bias" ? RefineHeuristic::layer_bias
                                                                     : RefineHeuristic::all;
                return nn.refine(nn_orders_of(orders), heuristic, options);
            },
            py::arg("orders"), py::arg("heuristic"), py::arg("max_order") = 5,
            py::arg("type") = "layer", py::arg("heuristic_name") = "approx_error",
            py::arg("gamma") = 0.1,
            "The orders (one list per neuron for every layer) after one step of CORA's refine");

    // the neural network controlled system: reach, simulate and verify with keyword options
    py::class_<NeurNetContrSys>(m, "NeurNetContrSys",
                                "A NonlinearSys plant whose first inputs come from a neural "
                                "network that is sampled every dt.")
        .def(py::init<NonlinearSys, NeuralNetwork, double>(), py::arg("plant"), py::arg("nn"),
             py::arg("dt"))
        .def_property_readonly("dim", &NeurNetContrSys::dim, "The number of states of the plant")
        .def_property_readonly("dt", &NeurNetContrSys::dt, "The sampling time")
        // reach from a zonotope or a polynomial zonotope, with the options as keywords
        .def(
            "reach",
            [](const NeurNetContrSys &sys, const py::object &X0, double t_final,
               const py::kwargs &kwargs) -> py::object {
                const std::optional<Zonotope> U =
                    kwargs.contains("input_set") && !kwargs["input_set"].is_none()
                        ? std::optional<Zonotope>(py::cast<Zonotope>(kwargs["input_set"]))
                        : std::nullopt;
                const ClosedLoopOptions options = closed_loop_options(kwargs);
                const std::optional<TimedSpecification> spec = timed_specification(kwargs);
                if (py::isinstance<PolyZonotope>(X0))
                    return closed_loop_dict(
                        sys.reach(py::cast<PolyZonotope>(X0), U, t_final, options, spec));
                return closed_loop_dict(
                    sys.reach(py::cast<Zonotope>(X0), U, t_final, options, spec));
            },
            py::arg("initial_set"), py::arg("t_final"),
            // the keywords and the dict that comes back
            "reach(X0, t_final, time_step=dt, input_set=U, spec=Specification, spec_time=(t0, t1), "
            "taylor_terms=4, zonotope_order=50, tensor_order=2, ...): a dict of the sets over and "
            "at the steps (time_interval, time_point, time) and completed, violated, exploded")
        // runs with the output held over a control period
        .def(
            "simulate",
            [](const NeurNetContrSys &sys, const py::object &x0, double t_final, double time_step,
               const py::object &u) {
                const ClosedLoopTrajectories T = sys.simulate(
                    point_of(x0, "x0"),
                    u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "u")), t_final,
                    time_step);
                return py::make_tuple(py::cast(T.time), stack_time(T.x));
            },
            py::arg("x0"), py::arg("t_final"), py::arg("time_step"), py::arg("u") = py::none(),
            "The times and the states (steps + 1, N, n) of the runs from the rows x0 (N, n)")
        // CORA's verify: random runs, then the reach, and the verdict as a string
        .def(
            "verify",
            [](const NeurNetContrSys &sys, const py::object &X0, double t_final, int64_t points,
               cora::Rng &rng, const py::kwargs &kwargs) {
                const std::optional<Zonotope> U =
                    kwargs.contains("input_set") && !kwargs["input_set"].is_none()
                        ? std::optional<Zonotope>(py::cast<Zonotope>(kwargs["input_set"]))
                        : std::nullopt;
                const ClosedLoopOptions options = closed_loop_options(kwargs);
                const TimedSpecifications specs = timed_specifications(kwargs);
                // the specification is required, the verdict of either kind of start set
                if (specs.empty())
                    CORA_FAIL(Error::wrong_value,
                              "verify: give the specification as spec= or specs=");
                // the splitting of the initial set, then the verdict of either kind of start set
                VerifySplit split;
                if (kwargs.contains("split_depth"))
                    split.depth = py::cast<int>(kwargs["split_depth"]);
                if (kwargs.contains("split_threads"))
                    split.max_threads = py::cast<int>(kwargs["split_threads"]);
                // the sets of the closed loop are reached from the start set
                const ClosedLoopVerdict v = py::isinstance<PolyZonotope>(X0)
                                                ? sys.verify(py::cast<PolyZonotope>(X0), U, t_final,
                                                             options, specs, points, rng, split)
                                                : sys.verify(py::cast<Zonotope>(X0), U, t_final,
                                                             options, specs, points, rng, split);
                return v.verdict == Verdict::verified    ? "VERIFIED"
                       : v.verdict == Verdict::falsified ? "FALSIFIED"
                                                         : "UNKNOWN";
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("points"), py::arg("rng"),
            "verify(X0, t_final, points, rng, time_step=dt, spec=Specification, "
            "specs=[Specification | "
            "(Specification, (t0, t1))], split_depth=0, "
            "split_threads=8, poly_method='singh', ...): 'VERIFIED', 'FALSIFIED' or 'UNKNOWN' "
            "(CORA's verify with splitR0 = split_depth)");
}

// Plotting ----------------------------------------------------------------------------------------
// The plotting logic is C++ (plot/plot.h): a Figure collects layers, Python draws them.

/// A color from Python: a CORA identifier ("CORA:red") or an RGB triple.
Color color_of(const py::handle &value) {
    if (py::isinstance<py::str>(value)) return Color(py::cast<std::string>(value));
    const std::vector<double> rgb = py::cast<std::vector<double>>(value);
    if (rgb.size() != 3)
        CORA_FAIL(Error::wrong_value, "cora.plot: a color is a CORA identifier such as "
                                      "'CORA:red' or an (r, g, b) triple");
    return Color(rgb[0], rgb[1], rgb[2]);
}

/// The plot options given as keyword arguments, named as in PlotOptions.
PlotOptions options_of(const py::kwargs &kwargs) {
    PlotOptions o;
    const std::vector<std::string> known = {
        "label",  "color", "face_color",  "edge_color", "face_alpha", "line_width", "unify",
        "filled", "set",   "time_points", "step",       "num_colors", "cidx"};
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        // the options of a layer, by keyword
        if (key == "label")
            o.label = py::cast<std::string>(item.second);
        else if (key == "color")
            o.color = color_of(item.second);
        else if (key == "face_color")
            o.face_color = color_of(item.second);
        else if (key == "edge_color")
            o.edge_color = color_of(item.second);
        else if (key == "face_alpha")
            o.face_alpha = py::cast<double>(item.second);
        else if (key == "line_width")
            o.line_width = py::cast<double>(item.second);
        else if (key == "unify")
            o.unify = py::cast<bool>(item.second);
        else if (key == "filled")
            o.filled = py::cast<bool>(item.second);
        else if (key == "set")
            o.set = py::cast<std::string>(item.second);
        else if (key == "time_points")
            o.time_points = py::cast<bool>(item.second);
        // how the sets are drawn over time and in color
        else if (key == "step")
            o.step = py::cast<int>(item.second);
        else if (key == "num_colors")
            o.num_colors = py::cast<int>(item.second);
        else if (key == "cidx")
            o.cidx = py::cast<int>(item.second);
        else
            CORA_FAIL(Error::redundant_name_value_pair,
                      "cora.plot: unknown option '" + key + "'" + did_you_mean(key, known));
    }
    return o;
}

/// The TikZ options given as keyword arguments, named as in TikzOptions.
TikzOptions tikz_options_of(const py::kwargs &kwargs) {
    TikzOptions o;
    const std::vector<std::string> known = {"standalone",    "coramacs", "thin",  "thin_tolerance",
                                            "external_data", "width",    "height"};
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        // the options of the TikZ output, by keyword
        if (key == "standalone")
            o.standalone = py::cast<bool>(item.second);
        else if (key == "coramacs")
            o.coramacs = py::cast<bool>(item.second);
        else if (key == "thin")
            o.thin = py::cast<bool>(item.second);
        else if (key == "thin_tolerance")
            o.thin_tolerance = py::cast<double>(item.second);
        else if (key == "external_data")
            o.external_data = py::cast<bool>(item.second);
        else if (key == "width")
            o.width = py::cast<std::string>(item.second);
        else if (key == "height")
            o.height = py::cast<std::string>(item.second);
        else
            CORA_FAIL(Error::redundant_name_value_pair,
                      "save_tikz: unknown option '" + key + "'" + did_you_mean(key, known));
    }
    return o;
}

// the colors as triples
py::tuple rgb(const Color &c) { return py::make_tuple(c.r, c.g, c.b); }

/// A layer of a figure as a dict, for the code that draws it.
py::dict layer_dict(const Figure::Layer &l) {
    py::dict d;
    switch (l.kind) {
    case Figure::Kind::polygons:
        d["kind"] = "polygons";
        break;
    case Figure::Kind::polyline:
        d["kind"] = "polyline";
        break;
    case Figure::Kind::points:
        d["kind"] = "points";
        break;
    case Figure::Kind::region:
        d["kind"] = "region";
        break;
    case Figure::Kind::surface:
        d["kind"] = "surface";
        break;
    }
    py::list polygons, faces;
    // the polygons and faces of a layer as arrays
    for (const Outline &p : l.polygons) polygons.append(polygon_array(p));
    for (const std::vector<Point3> &f : l.faces) faces.append(points3_array(f));
    d["polygons"] = polygons;
    d["faces"] = faces;
    d["edge"] = rgb(l.edge);
    d["face"] = l.filled || l.kind == Figure::Kind::region ? py::object(rgb(l.face)) : py::none();
    d["unify"] = l.unify;
    d["face_alpha"] = l.face_alpha;
    d["dashed"] = l.dashed;
    d["line_width"] = l.line_width;
    d["radius"] = l.radius;
    d["a"] = py::make_tuple(l.a[0], l.a[1]);
    d["b"] = l.b;
    d["sign"] = l.sign;
    d["label"] = l.label;
    d["zorder"] = l.zorder;
    return d;
}

/// The time points of a simulation (steps, N, n) from torch or numpy as one Tensor (N, n) each.
std::vector<Tensor> trajectories(const py::object &o) {
    std::vector<Tensor> x;
#ifdef CORACPP_PYTHON_TORCH
    py::detail::make_caster<torch::Tensor> torch_caster;
    if (torch_caster.load(o, /*convert=*/false)) {
        for (const torch::Tensor &t : py::cast<torch::Tensor>(o).unbind(0))
            x.push_back(from_torch(t));
        return x;
    }
#endif
    for (const py::handle &step : o) x.push_back(host_tensor(step, false));
    return x;
}

/// The verify options from keywords: each keyword one field of NnVerifyOptions.
NnVerifyOptions verify_options_of(const NnVerifyOptions &o, const py::kwargs &kwargs) {
    py::object holder = py::cast(o);
    for (const auto &[key, value] : kwargs) {
        const std::string name = py::cast<std::string>(key);
        if (!py::hasattr(holder, name.c_str()))
            CORA_FAIL(Error::wrong_field_value, "NnVerifyOptions: no option '" + name + "'");
        py::setattr(holder, name.c_str(), value);
    }
    return py::cast<NnVerifyOptions>(holder);
}

void bind_verify(py::module_ &m) {
    // the options of verify, CORA's names, as attributes and keywords
    py::class_<NnVerifyOptions> options(m, "NnVerifyOptions",
                                        "The options of NeuralNetwork.verify, named after CORA's "
                                        "options.nn (docs/nn_verification.md)");
    options
        .def(py::init([](const py::kwargs &kwargs) {
                 return verify_options_of(NnVerifyOptions{}, kwargs);
             }),
             "The defaults, with any field given as a keyword")
        .def("validate", &NnVerifyOptions::validate,
             "Raises for an unknown strategy name or option value")
        .def_property(
            "dtype", [](const NnVerifyOptions &o) { return std::string(dtype_name(o.dtype)); },
            [](NnVerifyOptions &o, const std::string &name) {
                if (name != "float32" && name != "float64")
                    CORA_FAIL(Error::wrong_field_value,
                              "NnVerifyOptions: dtype must be 'float32' or 'float64'");
                o.dtype = name == "float32" ? DType::float32 : DType::float64;
            },
            "The dtype of the search: 'float32' or 'float64' (the bounds are float64)");
#define CORA_VERIFY_FIELD(name, doc) options.def_readwrite(#name, &NnVerifyOptions::name, doc)
    // the attacks and their order
    CORA_VERIFY_FIELD(falsification_method, "The attack: 'pgd', 'fgsm', 'center', 'zonotack'");
    CORA_VERIFY_FIELD(falsification_order, "'attack-first' or 'bound-first'");
    CORA_VERIFY_FIELD(attack_time_share, "The share of the timeout of the first attack");
    CORA_VERIFY_FIELD(attack_first_rounds, "The rounds of the first attack at most");
    CORA_VERIFY_FIELD(pgd_steps, "PGD: the steps per round");
    CORA_VERIFY_FIELD(pgd_restarts, "PGD: the restarts per box (per target with pgd_targeted)");
    CORA_VERIFY_FIELD(pgd_targeted, "PGD: restarts per polytope of the case, each toward its own");
    CORA_VERIFY_FIELD(pgd_step_size, "PGD: the step as a share of the box radius");
    CORA_VERIFY_FIELD(pgd_decay, "PGD: the factor of the step at each decay point");
    CORA_VERIFY_FIELD(pgd_decay_at, "PGD: the decay points as shares of the steps");
    // the PGD steps, hops and polish
    CORA_VERIFY_FIELD(pgd_step_sizes,
                      "PGD: the steps of the restarts as shares of the radius, cycled");
    CORA_VERIFY_FIELD(pgd_step_decay, "PGD: the factor of the step at every step");
    CORA_VERIFY_FIELD(pgd_momentum, "PGD: the momentum of the gradient whose sign is the step");
    // PGD's hops and polish
    CORA_VERIFY_FIELD(pgd_hops, "PGD: the hops of the best points after each round");
    CORA_VERIFY_FIELD(pgd_hop_steps, "PGD: the steps of a hop");
    CORA_VERIFY_FIELD(pgd_hop_keep, "PGD: the best points that hop");
    CORA_VERIFY_FIELD(pgd_hop_jumps, "PGD: the jumps of the hops as shares of the radius, in turn");
    CORA_VERIFY_FIELD(pgd_polish_steps,
                      "PGD: the Adam steps polishing the best points near a basin");
    CORA_VERIFY_FIELD(pgd_polish_step, "PGD: the polish's step as a share of the radius");
    CORA_VERIFY_FIELD(pgd_polish_every, "PGD: the hops between polishes");
    CORA_VERIFY_FIELD(pgd_polish_keep, "PGD: the best points that are polished");
    CORA_VERIFY_FIELD(pgd_sign_windows,
                      "PGD: the half-width of the sign's straight-through gradient, per round");
    CORA_VERIFY_FIELD(lean_root_check,
                      "Each box first by one unrecorded zonotope of all its factors");
    CORA_VERIFY_FIELD(native_conv, "The convolutions by the tensors' own operation (cuDNN)");
    CORA_VERIFY_FIELD(root_check_first, "The bounding's first batch before the first attack");
    CORA_VERIFY_FIELD(max_candidates, "The confirm checks per attack step at most");
    CORA_VERIFY_FIELD(pgd_min_steps, "The PGD steps that the shrunk restarts fit in the time");
    CORA_VERIFY_FIELD(seed, "The seed of the restarts");
    // the bounding and its splits
    CORA_VERIFY_FIELD(bounding_method, "'zonotope', 'conzonotope' or 'zonotope-alpha'");
    CORA_VERIFY_FIELD(input_split_heuristic, "CORA's input_split_heuristic");
    CORA_VERIFY_FIELD(neuron_split_heuristic, "CORA's neuron_split_heuristic, or 'none'");
    CORA_VERIFY_FIELD(num_splits, "The pieces per split");
    CORA_VERIFY_FIELD(num_dimensions, "The input dimensions split per set");
    CORA_VERIFY_FIELD(verify_dequeue_type, "'front', 'back' (zonotope) or 'half-half'");
    CORA_VERIFY_FIELD(verify_enqueue_type, "'prepend' or 'append'");
    CORA_VERIFY_FIELD(max_verif_iter, "The batches of the branch and bound at most");
    CORA_VERIFY_FIELD(verified_margin, "The margin of a verified row");
    CORA_VERIFY_FIELD(folded_margin, "A folded property's verified_margin at most");
    CORA_VERIFY_FIELD(folded_bounding, "A folded property: nn_verify's FOLDED_BOUNDING");
    CORA_VERIFY_FIELD(fold_one_group, "A property folded in one group is folded as well");
    CORA_VERIFY_FIELD(parts_second_round, "The parts left open by their share: once more");
    CORA_VERIFY_FIELD(folded_rounding, "folded_margin plus the bounds' float64 rounding bound");
    CORA_VERIFY_FIELD(memory_budget, "Bytes per set; 0: 1 GiB");
    CORA_VERIFY_FIELD(batch_memory_budget, "Bytes per batch of sets; 0: memory_budget");
    CORA_VERIFY_FIELD(device, "Where the network goes ('cpu', 'cuda'); empty: its own");
    // CORA's verify
    CORA_VERIFY_FIELD(refinement_method, "'zonotack' or 'naive'");
    CORA_VERIFY_FIELD(bab_falsification_method, "CORA's falsification_method in the search");
    CORA_VERIFY_FIELD(num_init_gens, "The input generators (inf: all)");
    CORA_VERIFY_FIELD(num_approx_err, "The error generators per layer (inf: all)");
    CORA_VERIFY_FIELD(approx_error_order, "'sensitivity*length', 'length' or 'sequential'");
    CORA_VERIFY_FIELD(poly_method, "'bounds' or 'singh'");
    CORA_VERIFY_FIELD(conzonotope_bounding_method, "'fourier-motzkin' or 'dual-iter'");
    CORA_VERIFY_FIELD(polytope_bound_approx_max_iter, "The Fourier-Motzkin passes");
    CORA_VERIFY_FIELD(refinement_max_iter, "The propagations of Prop. 2 per set, plus one");
    CORA_VERIFY_FIELD(
        refinement_min_move,
        "A child leaves Prop. 2's passes once its box moves by at most this; 0: none");
    CORA_VERIFY_FIELD(num_neuron_splits, "The neurons split per set");
    // the neuron splits, the ReLU rows, the batches and the repairs
    CORA_VERIFY_FIELD(neuron_split_position, "'zero' or 'middle'");
    CORA_VERIFY_FIELD(num_relu_constraints, "The ReLU rows per set (inf: all)");
    CORA_VERIFY_FIELD(relu_constraint_heuristic, "CORA's relu_constraint_heuristic");
    CORA_VERIFY_FIELD(relu_constraint_faces, "'cora' (two faces) or 'triangle' (and the chord)");
    CORA_VERIFY_FIELD(input_generator_heuristic, "CORA's input_generator_heuristic");
    CORA_VERIFY_FIELD(mini_batch_size, "The sets per batch at most");
    CORA_VERIFY_FIELD(exact_backprop, "CORA's exact_backprop: the gradient through the lines");
    CORA_VERIFY_FIELD(fourier_motzkin_order, "'cora' (fast) or 'coralean' (the oracle's)");
    // Phase 2: the backward bound, the dual certificate, the slopes
    CORA_VERIFY_FIELD(backward_bound, "The check also takes CROWN's backward bound");
    CORA_VERIFY_FIELD(dual_certificate, "The check also takes the Lagrangian bound of the rows");
    CORA_VERIFY_FIELD(dual_iterations, "dual_certificate: Adam steps on the multipliers");
    CORA_VERIFY_FIELD(dual_step_size, "dual_certificate: Adam's step on the multipliers");
    CORA_VERIFY_FIELD(dual_relu_rows, "dual_certificate: crossing ReLUs whose faces are rows");
    // relu-bab: the root and the nodes
    CORA_VERIFY_FIELD(relu_bab_dual_steps, "relu-bab: dual steps per node from its parent's");
    CORA_VERIFY_FIELD(relu_bab_witnesses, "relu-bab: nodes per depth whose factors are candidates");
    CORA_VERIFY_FIELD(relu_bab_frontier_bytes,
                      "relu-bab: open nodes' bytes at most; 0: 1/4 budget");
    CORA_VERIFY_FIELD(relu_bab_memory_budget,
                      "relu-bab: the root set's bytes; 0: 3/4 of the batch budget");
    CORA_VERIFY_FIELD(relu_bab_init_gens, "relu-bab: the root's input generators at most");
    CORA_VERIFY_FIELD(relu_bab_order, "relu-bab: the split order, 'output' or 'error'");
    CORA_VERIFY_FIELD(relu_bab_faces, "relu-bab: the next unsplit neurons' faces per node");
    CORA_VERIFY_FIELD(relu_bab_root_steps, "relu-bab: dual steps of the root's faces");
    CORA_VERIFY_FIELD(relu_bab_farkas_steps,
                      "relu-bab: dual steps of Farkas' certificate; 0: none");
    CORA_VERIFY_FIELD(relu_bab_alpha_iterations, "relu-bab: the root's slope steps, no patience");
    CORA_VERIFY_FIELD(relu_bab_crown_rounds,
                      "relu-bab: rounds of CROWN's bounds of the root's layers");
    CORA_VERIFY_FIELD(relu_bab_crown_iterations, "relu-bab: alpha-CROWN steps of those bounds");
    CORA_VERIFY_FIELD(relu_bab_crown_step, "relu-bab: Adam's step of those slopes");
    CORA_VERIFY_FIELD(relu_bab_crown_time_share,
                      "relu-bab: the slope steps' share of the time left");
    CORA_VERIFY_FIELD(relu_bab_crown_windows, "relu-bab: CROWN's bounds on receptive windows");
    // crown-bab: CROWN's node bound with the splits' multipliers
    CORA_VERIFY_FIELD(crown_bab_steps, "crown-bab: Adam steps on a node's slopes and multipliers");
    CORA_VERIFY_FIELD(crown_bab_root_steps, "crown-bab: the root's steps");
    CORA_VERIFY_FIELD(crown_bab_alpha_step, "crown-bab: Adam's step on the lower slopes");
    CORA_VERIFY_FIELD(crown_bab_beta_step, "crown-bab: Adam's step on the multipliers");
    CORA_VERIFY_FIELD(crown_bab_batch, "crown-bab: nodes bounded at once at most");
    CORA_VERIFY_FIELD(crown_bab_fsb, "crown-bab: look-ahead candidates per node; <= 1: BaBSR");
    CORA_VERIFY_FIELD(crown_bab_search,
                      "crown-bab: the steps in the search dtype, float64 decides");
    CORA_VERIFY_FIELD(crown_bab_memory_budget,
                      "crown-bab: bytes of one batch's passes; 0: half the batch budget");
    CORA_VERIFY_FIELD(crown_bab_witnesses,
                      "crown-bab: open nodes per batch whose corners are checked");
    // crown-bab: a product's planes per row
    CORA_VERIFY_FIELD(crown_product_steps, "crown-bab: root steps on the products' planes");
    CORA_VERIFY_FIELD(crown_product_step, "crown-bab: Adam's step on the products' planes");
    CORA_VERIFY_FIELD(crown_product_start, "crown-bab: the planes' mix the steps start at");
    CORA_VERIFY_FIELD(crown_product_iterations, "crown-bab: the layer bounds' steps with planes");
    CORA_VERIFY_FIELD(crown_product_max_share, "crown-bab: planes if a plain round is this cheap");
    CORA_VERIFY_FIELD(affine_bab, "crown-bab: first the branch and bound on the affine form");
    CORA_VERIFY_FIELD(affine_bab_slopes, "affine-bab: the ReLUs' slopes, 'crown' or 'chord'");
    CORA_VERIFY_FIELD(affine_bab_time_share, "affine-bab: its share of the time left at most");
    CORA_VERIFY_FIELD(affine_bab_search, "affine-bab: the steps in the search dtype");
    CORA_VERIFY_FIELD(affine_bab_bisections, "affine-bab: bisections of a step's line search");
    CORA_VERIFY_FIELD(affine_bab_polyak, "affine-bab: Polyak steps toward the margin first");
    CORA_VERIFY_FIELD(affine_bab_steps, "affine-bab: ascent steps on a node's multipliers");
    CORA_VERIFY_FIELD(affine_bab_batch, "affine-bab: nodes bounded at once at most");
    // CROWN's bounds of the layer inputs in the check
    CORA_VERIFY_FIELD(check_crown_rounds, "the check's rounds of CROWN's bounds of the layers");
    CORA_VERIFY_FIELD(check_crown_iterations, "the check's alpha-CROWN steps of those bounds");
    CORA_VERIFY_FIELD(crown_softmax_lse, "CROWN bounds a softmax above by its log-sum-exp");
    CORA_VERIFY_FIELD(look_ahead_candidates, "The candidates of the look-ahead heuristic fsb");
    CORA_VERIFY_FIELD(alpha_iterations, "zonotope-alpha: Adam steps on the ReLU slopes");
    CORA_VERIFY_FIELD(alpha_patience, "zonotope-alpha: steps without progress before it stops");
    CORA_VERIFY_FIELD(alpha_method, "zonotope-alpha: 'zonotope' (the lines) or 'crown' (backward)");
    // which sets Phase 2 optimizes, Adam's step, then the repairs
    CORA_VERIFY_FIELD(
        optimize_gap,
        "zonotope-alpha and dual_certificate: the largest gap of a set they optimize");
    CORA_VERIFY_FIELD(alpha_step_size, "zonotope-alpha: Adam's step on the slopes");
    CORA_VERIFY_FIELD(project_stale_factors, "Repair: the split rows keep the input factors");
    CORA_VERIFY_FIELD(drop_dummy_duplicates, "Repair: a dummy split drops its duplicate only");
    CORA_VERIFY_FIELD(remember_point_splits_only, "Repair: split bounds at a point center only");
// CORA's presets and the registered names
#undef CORA_VERIFY_FIELD
    // the preset of the competition, and CORA's own
    m.def(
        "vnncomp_options",
        [](const std::string &category, const py::kwargs &kwargs) {
            return verify_options_of(vnncomp_options(category), kwargs);
        },
        py::arg("category"),
        "The VNN-COMP preset of the benchmark (CORA's with Phase 2's bounds), with any field "
        "given as a keyword");
    m.def(
        "cora_vnncomp_options",
        [](const std::string &category, const py::kwargs &kwargs) {
            return verify_options_of(cora_vnncomp_options(category), kwargs);
        },
        py::arg("category"),
        "CORA's getDefaultVNNCOMPoptions of the benchmark, with any field given as a keyword");
    // the registered names of the strategies
    m.def(
        "verify_strategies",
        [] {
            py::dict out;
            out["attacks"] = attack_names();
            out["boundings"] = bounding_names();
            out["heuristics"] = heuristic_names();
            out["input_split_heuristics"] = input_split_heuristic_names();
            return py::object(std::move(out)); // Any in the stubs, as reach
        },
        "The registered strategy names of verify, by kind");
    // the verdict on a property, with the confirm check from Python
    auto nn = py::reinterpret_borrow<py::class_<NeuralNetwork>>(m.attr("NeuralNetwork"));
    nn.def(
        "verify",
        [](const NeuralNetwork &net, const py::object &lo, const py::object &hi,
           const std::vector<int64_t> &poly_case, const py::object &A, const py::object &b,
           double timeout, const std::optional<NnVerifyOptions> &verify_options,
           const py::object &confirm) {
            NnProperty property{tensor_of(lo, "lo"), tensor_of(hi, "hi"), poly_case,
                                tensor_of(A, "A"), tensor_of(b, "b")};
            // the Python check, called back for each candidate
            ConfirmFn check;
            if (!confirm.is_none())
                check =
                    [confirm](const std::vector<double> &x) -> std::optional<std::vector<double>> {
                    const py::object y =
                        confirm(py::array_t<double>(py::ssize_t(x.size()), x.data()));
                    if (y.is_none()) return std::nullopt;
                    return py::cast<std::vector<double>>(y);
                };
            const NnVerifyResult r =
                net.verify(property, timeout, verify_options.value_or(NnVerifyOptions{}), check);
            py::dict out;
            // the verdict, the counterexample and the counts as a dict
            out["status"] = r.status;
            out["x"] = r.x;
            out["y"] = r.y;
            out["stats"] = r.stats;
            out["note"] = r.note;
            return py::object(std::move(out)); // Any in the stubs, as reach
        },
        py::arg("lo"), py::arg("hi"), py::arg("poly_case"), py::arg("A"), py::arg("b"),
        py::arg("timeout"), py::arg("options") = py::none(), py::arg("confirm") = py::none(),
        "CORA's verify of the property: the input boxes lo, hi (C, n), the unsafe polytopes "
        "A (P, K, m) y <= b (P, K) of the cases poly_case (P); confirm(x) returns the output of a "
        "counterexample or None (default: the network's float64 output). A dict: status ('sat', "
        "'unsat', 'unknown'), x, y, stats, note");
}

void bind_plot(py::module_ &m) {
    // the figure holds the layers and the axes settings
    py::class_<Figure>(m, "Figure",
                       "The layers that plot puts into one axes, with every choice made.")
        .def(py::init<>())
        .def_readwrite("title", &Figure::title, "The title of the axes")
        .def_readwrite("legend_on", &Figure::legend_on, "Whether the labelled layers get a legend")
        .def_readwrite("xlabel", &Figure::xlabel, "The label of the x axis")
        .def_readwrite("ylabel", &Figure::ylabel, "The label of the y axis")
        .def_readwrite("zlabel", &Figure::zlabel, "The label of the z axis")
        .def_readwrite("equal_axes", &Figure::equal_axes,
                       "Whether one unit is as long on every axis")
        .def_readwrite("azimuth", &Figure::azimuth, "The azimuth of a 3-D view in degrees")
        .def_readwrite("elevation", &Figure::elevation, "The elevation of a 3-D view in degrees")
        .def_readwrite("xlim", &Figure::xlim, "The limits of the x axis, or None to fit the layers")
        .def_readwrite("ylim", &Figure::ylim, "The limits of the y axis, or None to fit the layers")
        .def_readwrite("zlim", &Figure::zlim, "The limits of the z axis, or None to fit the layers")
        .def_readonly("dimension", &Figure::dimension, "2, or 3 once a surface is drawn")
        // plot a set in the dims
        .def(
            "plot",
            [](Figure &fig, const ContSet &S, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) { plot(fig, S, dims, options_of(kwargs)); },
            py::arg("obj"), py::arg("dims"),
            "Draws a set, projected onto the one, two or three dimensions dims")
        .def(
            "plot",
            [](Figure &fig, const ReachSet &R, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) { plot(fig, R, dims, options_of(kwargs)); },
            py::arg("obj"), py::arg("dims"), "Draws the reachable sets, projected onto dims")
        .def(
            "plot",
            [](Figure &fig, const Specification &spec, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) { plot(fig, spec, dims, options_of(kwargs)); },
            py::arg("obj"), py::arg("dims"), "Draws the halfspaces of a specification onto dims")
        .def(
            "plot",
            [](Figure &fig, const py::object &data, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) {
                // Points (N, n) or the time points of a simulation (steps, N, n).
                const py::ssize_t ndim = py::hasattr(data, "ndim")
                                             ? py::cast<py::ssize_t>(data.attr("ndim"))
                                             : py::cast<py::ssize_t>(data.attr("dim")());
                if (ndim == 3)
                    plot(fig, trajectories(data), dims, options_of(kwargs));
                else
                    plot(fig, tensor_of(data, "the points"), dims, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dims"), "Draws points (N, n) or simulations (steps, N, n)")
        .def(
            "plot_over_time",
            [](Figure &fig, const ReachSet &R, int64_t dim, const py::kwargs &kwargs) {
                plot_over_time(fig, R, dim, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dim"), "Draws a dimension of a reachable set over time")
        .def(
            "plot_over_time",
            [](Figure &fig, const py::object &x, int64_t dim, double time_step,
               const py::kwargs &kwargs) {
                // a dimension of simulations over time
                plot_over_time(fig, trajectories(x), dim, time_step, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dim"), py::arg("time_step"),
            "Draws a dimension of simulations (steps, N, n) over time")
        .def(
            "plot_rand_point",
            [](Figure &fig, const ContSet &S, const std::vector<int64_t> &dims, int64_t N, Rng &rng,
               const py::kwargs &kwargs) {
                plot_rand_point(fig, S, dims, N, rng, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dims"), py::arg("num_points"), py::arg("rng"),
            "Draws random points of a set as dots")
        .def(
            "layers",
            [](const Figure &fig) {
                py::list layers;
                for (const Figure::Layer &l : fig.layers()) layers.append(layer_dict(l));
                return layers;
            },
            "All layers drawn, as dicts")
        // the layers are taken out of the figure
        .def(
            "take_layers",
            [](Figure &fig) {
                py::list layers;
                for (const Figure::Layer &l : fig.take_layers()) layers.append(layer_dict(l));
                return layers;
            },
            "The layers drawn since the last call, as dicts, and forgets them")
        .def(
            "limits",
            [](const Figure &fig, double pw, double ph) {
                const Figure::Limits l = fig.limits(pw, ph);
                return py::make_tuple(l.x0, l.x1, l.y0, l.y1, l.z0, l.z1);
            },
            py::arg("pw") = 0.0, py::arg("ph") = 0.0, "The axis limits (x0, x1, y0, y1, z0, z1)")
        .def("svg", &Figure::svg, "The figure as SVG text")
        .def("save", &Figure::save, py::arg("path"), "Writes the figure as an SVG file")
        .def(
            "tikz",
            [](const Figure &fig, const py::kwargs &kwargs) {
                // the figure as pgfplots code
                return fig.tikz(tikz_options_of(kwargs));
            },
            "The figure as pgfplots code")
        .def(
            "save_tikz",
            [](const Figure &fig, const std::string &path, const py::kwargs &kwargs) {
                fig.save_tikz(path, tikz_options_of(kwargs));
            },
            py::arg("path"), "Writes the figure as pgfplots code (and tables) to path")
        .def_static(
            "clip_region",
            [](const py::array_t<double, py::array::c_style | py::array::forcecast> &polygon,
               const std::array<double, 2> &a, double b, double sign) {
                Outline corners;
                auto view = polygon.unchecked<2>();
                for (py::ssize_t i = 0; i < view.shape(0); ++i)
                    corners.push_back({view(i, 0), view(i, 1)});
                // clip a polygon by a half-plane
                return polygon_array(Figure::clip_region(corners, a, b, sign));
            },
            py::arg("polygon"), py::arg("a"), py::arg("b"), py::arg("sign"),
            "The part of a polygon where sign * (a.x - b) >= 0");

    py::class_<FigureGrid>(m, "FigureGrid",
                           "Figures in rows and columns: SVG cells or a groupplot.")
        .def(py::init<int, int>(), py::arg("rows"), py::arg("cols"))
        .def_readwrite("share_x", &FigureGrid::share_x,
                       "Whether the cells of a column share their x axis")
        .def_readwrite("share_y", &FigureGrid::share_y,
                       "Whether the cells of a row share their y axis")
        .def_readwrite("width", &FigureGrid::width, "The width of the grid in pixels")
        .def_readwrite("height", &FigureGrid::height, "The height of the grid in pixels")
        .def_property_readonly("rows", &FigureGrid::rows, "The number of rows")
        .def_property_readonly("cols", &FigureGrid::cols, "The number of columns")
        .def(
            "at", [](FigureGrid &g, int row, int col) -> Figure & { return g.at(row, col); },
            py::arg("row"), py::arg("col"), py::return_value_policy::reference_internal,
            "The figure in a cell")
        // cells of a grid of figures
        .def(
            "set", [](FigureGrid &g, int row, int col, const Figure &f) { g.at(row, col) = f; },
            py::arg("row"), py::arg("col"), py::arg("figure"),
            "Puts a copy of a figure into a cell")
        .def("svg", &FigureGrid::svg, "The grid as SVG text")
        .def("save", &FigureGrid::save, py::arg("path"), "Writes the grid as an SVG file")
        .def(
            "tikz",
            [](const FigureGrid &g, const py::kwargs &kwargs) {
                return g.tikz(tikz_options_of(kwargs));
            },
            "The grid as one pgfplots groupplot")
        .def(
            "save_tikz",
            [](const FigureGrid &g, const std::string &path, const py::kwargs &kwargs) {
                g.save_tikz(path, tikz_options_of(kwargs));
            },
            py::arg("path"), "Writes the grid as pgfplots code (and tables) to path");

    m.def("use_cora_colors", &use_cora_colors, py::arg("scheme"),
          "'CORA:default' (the next color of CORA's order for every set) or 'CORA:contDynamics'");
    // the CORA colors
    m.def(
        "cora_color",
        [](const std::string &identifier, int num_colors, int cidx, double alpha) {
            return rgb(cora_color(identifier, num_colors, cidx, alpha));
        },
        py::arg("identifier"), py::arg("num_colors") = 1, py::arg("cidx") = 1,
        py::arg("alpha") = 0.2, "The RGB triple of a CORA color such as 'CORA:reachSet'");
    m.def(
        "cora_color",
        [](int number) { return rgb(cora_color("CORA:color" + std::to_string(number))); },
        py::arg("number"), "The RGB triple of the number-th color of CORA's palette");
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

void bind_lin_param_sys(py::module_ &m) {
    // the system, with B and c optional
    py::class_<LinParamSys>(m, "LinParamSys",
                            "The linear system x' = A x + B u + c, A in a matrix zonotope.")
        .def(py::init([](const Zonotope &A, const py::object &B, const py::object &c,
                         const std::string &type) {
                 const auto opt = [](const py::object &o, const char *what, bool is_matrix) {
                     if (o.is_none()) return std::optional<Tensor>();
                     return std::optional<Tensor>(is_matrix ? matrix_of(o, what)
                                                            : point_of(o, what));
                 };
                 // constant or varying parameters, as CORA's 'constParam' and 'varParam'
                 if (type != "constant" && type != "varying")
                     CORA_FAIL(Error::wrong_value,
                               "LinParamSys: type is 'constant' or 'varying', got '" + type + "'");
                 return LinParamSys(A, opt(B, "B", true), opt(c, "c", false),
                                    type == "constant" ? ParamType::constant : ParamType::varying);
             }),
             py::arg("A"), py::arg("B") = py::none(), py::arg("c") = py::none(),
             py::arg("type") = "constant",
             "A a matrix zonotope (n, n), B (n, m) and c (n) optional; type 'constant' or "
             "'varying'")
        // its parts, and reach
        .def_property_readonly("A", &LinParamSys::A, "The matrix zonotope of the system matrices")
        .def_property_readonly("dim", &LinParamSys::dim, "The number of states n")
        .def_property_readonly(
            "type",
            [](const LinParamSys &sys) {
                return std::string(sys.type() == ParamType::constant ? "constant" : "varying");
            },
            "'constant' or 'varying' parameters")
        .def(
            "reach",
            [](const py::object &self, const py::args &args, const py::kwargs &kwargs) {
                const LinParamSys &sys = py::cast<const LinParamSys &>(self);
                return run_with_kwargs<ReachProblem, alg::LinParamReach>(
                    self, "reach", args, kwargs, {},
                    [&](const ReachProblem &p, const alg::LinParamReach &a) {
                        // reach with the problem and the algorithm as keywords
                        return py::cast(sys.reach(p, a));
                    });
            },
            "reach(initial_set=X0, t_final=T, time_step=dt, taylor_terms=4, zonotope_order=50, "
            "intermediate_terms=2, comp_time_point=True, input_set=U): the reachable sets");
}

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

/// The time intervals of signal temporal logic.
void bind_stl_interval(py::module_ &m) {
    py::class_<StlInterval>(m, "StlInterval",
                            "A time interval [lb, ub] with open or closed ends, or the empty one")
        .def(py::init<>())
        .def(py::init<double>(), py::arg("x"))
        .def(py::init<double, double, bool>(), py::arg("lb"), py::arg("ub"),
             py::arg("closed") = true)
        .def(py::init<double, double, bool, bool>(), py::arg("lb"), py::arg("ub"), py::arg("lc"),
             py::arg("rc"))
        .def_static("empty", &StlInterval::empty, py::arg("n") = 1, "The empty interval")
        // the bounds and the ends
        .def_property_readonly("lower", &StlInterval::lower, "The lower bound")
        .def_property_readonly("upper", &StlInterval::upper, "The upper bound (may be inf)")
        .def_property_readonly("left_closed", &StlInterval::left_closed,
                               "Whether the lower bound is in the interval")
        .def_property_readonly("right_closed", &StlInterval::right_closed,
                               "Whether the upper bound is in the interval")
        .def_property_readonly("is_empty_object", &StlInterval::is_empty_object,
                               "Whether it is the empty interval")
        // the bounds as numbers
        .def("dim", &StlInterval::dim, "Always 1")
        .def(
            "infimum",
            [](const StlInterval &I) {
                const StlEndpoint e = I.infimum();
                return py::make_tuple(e.value, e.closed);
            },
            "The lower bound and whether it belongs to the interval")
        .def(
            "supremum",
            [](const StlInterval &I) {
                const StlEndpoint e = I.supremum();
                return py::make_tuple(e.value, e.closed);
            },
            "The upper bound and whether it belongs to the interval")
        .def(
            "interval", [](const StlInterval &I) { return py::cast(I.interval()); },
            "The closed Interval of the bounds")
        // the operations
        .def("and_", &StlInterval::and_, py::arg("other"), "The intersection")
        .def("plus", py::overload_cast<const StlInterval &>(&StlInterval::plus, py::const_),
             py::arg("other"), "The sum of the times")
        .def("plus", py::overload_cast<double>(&StlInterval::plus, py::const_), py::arg("c"),
             "The times moved by c")
        .def("plus", py::overload_cast<const Interval &>(&StlInterval::plus, py::const_),
             py::arg("J"), "The bounds moved by an Interval")
        .def("minus", py::overload_cast<const StlInterval &>(&StlInterval::minus, py::const_),
             py::arg("other"), "The differences of the times, clamped at 0")
        .def("minus", py::overload_cast<double>(&StlInterval::minus, py::const_), py::arg("c"),
             "The times moved down by c, clamped at 0")
        .def("minus", py::overload_cast<const Interval &>(&StlInterval::minus, py::const_),
             py::arg("J"), "The times moved down by an Interval, clamped at 0")
        // the Minkowski difference, closures and the halves of the time axis
        .def("minkowski_difference", &StlInterval::minkowski_difference, py::arg("sub"),
             py::arg("type") = "exact", "The Minkowski difference; type 'exact' or 'inner'")
        .def("left_closure", &StlInterval::left_closure, "Its lower end closed")
        .def("right_closure", &StlInterval::right_closure, "Its upper end closed")
        .def("to_left", &StlInterval::to_left, "The times from 0 up to its start")
        .def("to_right", &StlInterval::to_right, "The times after its end")
        // the comparisons
        .def("contains", py::overload_cast<double, Tol>(&StlInterval::contains, py::const_),
             py::arg("t"), py::arg("tol") = py::none(), "Whether the time t lies in it")
        .def("contains",
             py::overload_cast<const StlInterval &, Tol>(&StlInterval::contains, py::const_),
             py::arg("S"), py::arg("tol") = py::none(), "Whether the interval S lies in it")
        .def("isequal", &StlInterval::isequal, py::arg("other"), py::arg("tol") = py::none(),
             "Whether the intervals are equal up to tol")
        .def("representsa", &StlInterval::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether it is a set of the type 'emptySet', 'stlInterval', 'point' or 'origin'")
        .def("__eq__", [](const StlInterval &a, const StlInterval &b) { return a.isequal(b); })
        .def("__ne__", [](const StlInterval &a, const StlInterval &b) { return !a.isequal(b); })
        .def("__repr__", [](const StlInterval &I) { return "StlInterval" + I.to_string(); });
}

/// An STL expression from a Python operand: an StlExpr, or a number as a constant.
StlExpr stl_expr(const py::object &o) {
    if (py::isinstance<StlExpr>(o)) return o.cast<StlExpr>();
    return StlExpr(o.cast<double>());
}

/// The expressions and formulas of signal temporal logic.
void bind_stl(py::module_ &m) {
    py::class_<StlExpr>(
        m, "StlExpr",
        "An arithmetic expression over the state: variables, numbers, +, -, *, integer powers")
        .def(py::init<double>(), py::arg("c"), "The number c")
        .def_static("variable", &StlExpr::variable, py::arg("name"), py::arg("index"),
                    "The variable of that name and 0-based index")
        .def_static("variables", &StlExpr::variables, py::arg("name"), py::arg("n"),
                    "The variables name1, ..., namen (CORA's stl(name, n))")
        .def_property_readonly("name", &StlExpr::name, "The name of a variable")
        .def_property_readonly("index", &StlExpr::index, "The 0-based index of a variable")
        .def_property_readonly("value", &StlExpr::value, "The value of a number")
        // the queries, the arithmetic operators and the comparisons
        .def("variable_names", &StlExpr::variable_names, "The names of the variables in it")
        .def("is_linear", &StlExpr::is_linear, "Whether it is linear in the variables")
        .def("power", &StlExpr::power, py::arg("k"), "The power with the integer exponent k")
        .def("isequal", &StlExpr::isequal, py::arg("other"),
             "Same structure up to commuting + and *")
        .def("__add__", [](const StlExpr &a, const py::object &b) { return a.plus(stl_expr(b)); })
        .def("__radd__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).plus(a); })
        .def("__sub__", [](const StlExpr &a, const py::object &b) { return a.minus(stl_expr(b)); })
        .def("__rsub__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).minus(a); })
        .def("__mul__", [](const StlExpr &a, const py::object &b) { return a.times(stl_expr(b)); })
        .def("__rmul__", [](const StlExpr &a, const py::object &c) { return stl_expr(c).times(a); })
        .def("__pow__", [](const StlExpr &a, double k) { return a.power(k); })
        // a comparison of expressions is a formula
        .def("__lt__", [](const StlExpr &a, const py::object &b) { return a.lt(stl_expr(b)); })
        .def("__le__", [](const StlExpr &a, const py::object &b) { return a.le(stl_expr(b)); })
        .def("__gt__", [](const StlExpr &a, const py::object &b) { return a.gt(stl_expr(b)); })
        .def("__ge__", [](const StlExpr &a, const py::object &b) { return a.ge(stl_expr(b)); })
        .def("__str__", &StlExpr::to_string)
        .def("__repr__", [](const StlExpr &e) { return "StlExpr(" + e.to_string() + ")"; });
    // the formulas: construction, the logic, the temporal operators and the rewriting
    py::class_<Stl>(m, "Stl", "A formula of signal temporal logic")
        .def(py::init<bool>(), py::arg("value"), "The formula true or false")
        // the properties of a node
        .def_property_readonly("temporal", &Stl::temporal, "Whether a temporal operator occurs")
        .def_property_readonly("id", &Stl::id, "The identifier of an atomic part (0: none)")
        .def_property_readonly("lower", &Stl::from,
                               "The start of the window of a temporal operator")
        .def_property_readonly("upper", &Stl::to, "The end of the window of a temporal operator")
        // the logic and the temporal operators
        .def("not_", &Stl::not_, "The negation")
        .def("and_", &Stl::and_, py::arg("other"), "The conjunction")
        .def("or_", &Stl::or_, py::arg("other"), "The disjunction")
        .def("implies", &Stl::implies, py::arg("other"), "The implication ~self | other")
        .def("next", &Stl::next, py::arg("a"), "The formula holds a time units later")
        .def("finally_", &Stl::finally, py::arg("time"),
             "The formula holds at some time of the window")
        .def("globally", &Stl::globally, py::arg("time"),
             "The formula holds at every time of the window")
        .def("until", &Stl::until, py::arg("other"), py::arg("time"),
             "self until other within the window")
        .def("release", &Stl::release, py::arg("other"), py::arg("time"),
             "self releases other within the window")
        .def("isequal", &Stl::isequal, py::arg("other"), "Same structure up to commuting & and |")
        // the queries on a formula
        .def("get_variables", &Stl::get_variables, "The names of the variables occurring")
        .def(
            "get_times",
            [](const Stl &phi) {
                const StlTimes t = phi.get_times();
                return py::make_tuple(t.time_int, t.time_point);
            },
            "The windows and the points at which the identified parts are evaluated")
        .def("maximum_time", &Stl::maximum_time, "The latest time the formula looks at")
        .def("minimum_time", &Stl::minimum_time, "The earliest time the formula looks at")
        // the normal forms
        .def("desugar", &Stl::desugar, "Only until and the logic")
        .def("negation_normal_form", &Stl::negation_normal_form,
             "Negations at the comparisons only")
        // the normal forms of the logic
        .def("eliminate_true_false", &Stl::eliminate_true_false,
             "Without true and false below operators")
        .def(
            "conjunctive_normal_form",
            [](const Stl &phi, bool nnf) {
                return phi.conjunctive_normal_form(nnf ? StlNnf::given : StlNnf::compute);
            },
            py::arg("nnf") = false,
            "The conjunctive normal form; nnf: the formula is in negation normal form")
        // the disjunctive form takes the same flag
        .def(
            "disjunctive_normal_form",
            [](const Stl &phi, bool nnf) {
                return phi.disjunctive_normal_form(nnf ? StlNnf::given : StlNnf::compute);
            },
            py::arg("nnf") = false,
            "The disjunctive normal form; nnf: the formula is in negation normal form")
        .def("assign_identifiers", &Stl::assign_identifiers,
             "The formula with its non-temporal parts numbered, and those parts")
        .def("combine_next", &Stl::combine_next, "Nested next operators merged")
        .def("get_clauses", &Stl::get_clauses, py::arg("type") = "cnf",
             "The conjuncts or disjuncts")
        // the trace checks: x is (m, n), one state per row, t the m times
        .def(
            "model_check_trace",
            [](const Stl &phi, const py::object &x, const std::vector<double> &t) {
                return phi.model_check_trace(matrix_of(x, "the states"), t);
            },
            py::arg("x"), py::arg("t"), "Whether the uniformly sampled trace satisfies the formula")
        .def(
            "robustness",
            [](const Stl &phi, const py::object &x, const std::vector<double> &t) {
                return phi.robustness(matrix_of(x, "the states"), t);
            },
            py::arg("x"), py::arg("t"),
            "The robustness of the trace: positive if it satisfies the formula")
        // the predicates and the Python operators
        .def("is_predicate", &Stl::is_predicate, "Whether it is a conjunction of comparisons")
        .def("is_linear_predicate", &Stl::is_linear_predicate,
             "Whether it is a conjunction of linear comparisons")
        .def("__and__", [](const Stl &a, const Stl &b) { return a.and_(b); })
        .def("__or__", [](const Stl &a, const Stl &b) { return a.or_(b); })
        .def("__invert__", [](const Stl &a) { return a.not_(); })
        .def("__eq__", &Stl::isequal)
        .def("__ne__", [](const Stl &a, const Stl &b) { return !a.isequal(b); })
        .def("__str__", &Stl::to_string)
        .def("__repr__", [](const Stl &phi) { return "Stl(" + phi.to_string() + ")"; });
}

void bind_specification(py::module_ &m) {
    auto specification =
        py::class_<Specification>(
            m, "Specification",
            "A set the reachable sets must lie in (safe_set) or must not touch "
            "(unsafe_set), typically a Polytope.")
            // the set is of any class; the set classes decide
            .def_static(
                "safe_set", [](const py::object &S) { return Specification::safe_set(set_of(S)); },
                py::arg("S"), "A safe set: the reachable sets must lie in the set S")
            .def_static(
                "unsafe_set",
                [](const py::object &S) { return Specification::unsafe_set(set_of(S)); },
                py::arg("S"), "An unsafe set: the reachable sets must not touch the set S")
            .def_static(
                "custom",
                [](const py::function &holds) {
                    // the predicate gets the set as its Python class, under the GIL
                    return Specification::custom([holds](const ContSet &S) {
                        py::gil_scoped_acquire gil;
                        return py::cast<bool>(
                            holds(py::cast(&S, py::return_value_policy::reference)));
                    });
                },
                py::arg("holds"),
                // the predicate is the whole specification
                "A predicate on the set: holds(S) is True where the specification holds")
            // the type, the window and the locations
            .def_property_readonly(
                "type",
                [](const Specification &spec) {
                    // the name of the type as CORA spells it, in snake case
                    switch (spec.type()) {
                    case SpecType::custom:
                        return "custom";
                    case SpecType::invariant:
                        return "invariant";
                    case SpecType::logic:
                        return "logic";
                    case SpecType::safe_set:
                        return "safe_set";
                    default:
                        return "unsafe_set";
                    }
                },
                "'safe_set', 'unsafe_set', 'invariant', 'custom' or 'logic'")
            // the logic specification and its formula
            .def_static("logic", &Specification::logic, py::arg("formula"),
                        "A temporal logic specification: traces must satisfy the formula")
            .def_property_readonly("formula", &Specification::formula,
                                   py::return_value_policy::copy,
                                   "The formula of a logic specification")
            .def_static(
                "invariant",
                [](const py::object &S) { return Specification::invariant(set_of(S)); },
                py::arg("S"), "An invariant: the reachable sets must intersect the set S")
            // the window and the locations
            .def("with_time", &Specification::with_time, py::arg("t0"), py::arg("t1"),
                 "The same specification, active in the time window [t0, t1]")
            .def("with_locations", &Specification::with_locations, py::arg("locations"),
                 "The same specification, active in these locations (0-based)")
            .def_property_readonly(
                "time",
                [](const Specification &spec) -> py::object {
                    if (!spec.time()) return py::none();
                    return py::make_tuple(spec.time()->first, spec.time()->second);
                },
                "The window (t0, t1) in which it is active, or None")
            .def_property_readonly("locations", &Specification::locations,
                                   "The locations in which it is active (empty: everywhere)")
            // checks against a time, a reach set and points
            .def(
                "check",
                [](const Specification &spec, const ContSet &S,
                   const std::pair<double, double> &time) { return spec.check(S, time); },
                py::arg("S"), py::arg("time"),
                "Whether the set S over the time (t0, t1) satisfies it")
            .def(
                "check",
                [](const Specification &spec, const ReachSet &R, Tol tol) {
                    return spec.check(R, tol);
                },
                py::arg("reach_set"), py::arg("tol") = py::none(),
                "Whether the reachable sets satisfy it, steps and time points against its time "
                "window")
            // points, with the times of a timed specification
            .def(
                "check_points",
                [](const Specification &spec, const py::object &points,
                   const std::vector<double> &times) {
                    return spec.check_points(matrix_of(points, "the points"), times);
                },
                py::arg("points"), py::arg("times") = std::vector<double>(),
                "Whether the points (N, n) satisfy it; times: none, one or one per point")
            // projection and equality
            .def("project", &Specification::project, py::arg("dims"),
                 "The specification with the set projected onto dims (0-based)")
            .def("isequal", &Specification::isequal, py::arg("other"), py::arg("tol") = py::none(),
                 "Whether the specifications are equal up to tol")
            // == and != compare up to the default tolerance
            .def("__eq__",
                 [](const Specification &a, const Specification &b) { return a.isequal(b); })
            .def("__ne__",
                 [](const Specification &a, const Specification &b) { return !a.isequal(b); })
            .def_property_readonly(
                "set", [](const Specification &spec) { return object_of(spec.set()); },
                "The set of a safe or unsafe specification")
            .def(
                "check", [](const Specification &spec, const ContSet &S) { return spec.check(S); },
                py::arg("S"), "Whether the set satisfies the specification")
            .def(
                "check",
                [](const Specification &spec, const std::vector<Zonotope> &sets) {
                    // whether every set of a list satisfies the specification
                    return spec.check(sets);
                },
                py::arg("sets"), "Whether every set of a list (such as R.time_interval) does")
            // the first set that violates it
            .def(
                "first_violation",
                [](const Specification &spec, const std::vector<Zonotope> &sets) {
                    return spec.first_violation(sets);
                },
                py::arg("sets"), "The index of the first violating set, or -1");

    // the operations on lists of specifications
    specification.def_static("add", &add, py::arg("specs1"), py::arg("specs2"),
                             "The specifications of both lists in one list");
    specification.def_static("split_logic", &split_logic, py::arg("specs"),
                             "The specifications that are no logic, and those that are");
    specification.def_static("is_empty", &is_empty, py::arg("specs"),
                             "Whether the list holds no specification");
    specification.def_static(
        "isequal_lists",
        [](const std::vector<Specification> &a, const std::vector<Specification> &b, Tol tol) {
            return isequal(a, b, tol);
        },
        py::arg("specs1"), py::arg("specs2"), py::arg("tol") = py::none(),
        "Whether two lists hold the same specifications in any order");
    // the inverse and the robustness
    specification.def_static("inverse", &inverse, py::arg("specs"),
                             "The inverse of untimed safe sets, or of untimed unsafe sets");
    specification.def_static(
        "robustness",
        [](const std::vector<Specification> &specs, const py::object &points,
           const std::optional<std::vector<double>> &times) -> py::object {
            const Tensor P = matrix_of(points, "the points");
            if (times) return py::float_(robustness(specs, P, *times));
            return values(robustness(specs, P));
        },
        py::arg("specs"), py::arg("points"), py::arg("times") = py::none(),
        "The signed distance of the points (N, n) to the specifications (the least over a list): "
        "one value per point, or with times the least over the points in the windows");
}

/// The oracle of CORALean as `cora.lean`: the same names as cora::lean; vectors are 1-D arrays.
void bind_lean(py::module_ &top) {
    using DType = PyScope<lean::DTypeScope, std::string>;
    py::module_ m =
        top.def_submodule("lean", "Sound float sets computed by CORALean (needs CORACPP_ORACLE)");
    bind_scope<lean::DTypeScope, std::string>(m, "_DTypeScope", "A dtype in a with block");
    m.def(
        "dtype", [](const std::string &spec) { return new DType{spec, std::nullopt}; },
        py::arg("spec"),
        "with cora.lean.dtype('ieee:binary32'): new lean objects in that dtype in the block; "
        "'binary64', 'ieee:<format>', 'dyadic:<p>', 'fixedpoint:<f>', 'float', 'nearest'");
    m.def("set_default_dtype", &lean::set_default_dtype, py::arg("spec"),
          "The dtype of threads without a cora.lean.dtype block");
    m.def("current_dtype", &lean::dtype, "This thread's dtype");
    m.def("serves", &lean::serves, py::arg("op"),
          "Whether the running oracle serves the op, e.g. 'zonotope.enlarge' (an older one does "
          "not)");

    using namespace pybind11::literals;
    using LI = lean::Interval;
    using LZ = lean::Zonotope;
    using LT = lean::Tensor;
    // an array converts to a lean tensor in the current dtype, a vector as CORA's column
    const auto tensor = [](const py::handle &x) {
        const Tensor t = point_of(x, "x");
        return LT::from(t.ndim() == 1 ? t.expand_dims(-1) : t);
    };

    // an array (or list) is a lean tensor wherever an operation takes one, in the current dtype
    py::class_<LT>(m, "Tensor", "A matrix of exact values in a dtype")
        .def(py::init(tensor), py::arg("x"), "Exact, or an error if a value is not representable")
        .def_static(
            "from_array", [](const py::object &x) { return LT::from(host_tensor(x, true)); },
            py::arg("x"), "Exact, or an error if a value is not representable in the dtype")
        // back to an array: a single column is a vector
        .def(
            "gather",
            [](const LT &T) {
                const Tensor g = T.gather();
                return values(g.shape().back() == 1 ? g.squeeze(-1) : g);
            },
            "The values as an array (a vector if one column); an error if one is not a double")
        .def(
            "round_to",
            [](const LT &T, const std::string &dtype, const std::string &mode) {
                auto [value, error] = T.round_to(dtype, mode);
                return std::make_pair(value, error);
            },
            py::arg("dtype"), py::arg("mode") = "nearest",
            "(value, error): the rounded values and an interval enclosing x - value")
        .def_property_readonly("dtype", &LT::dtype, "The dtype of the values");
    py::implicitly_convertible<py::array, LT>();
    py::implicitly_convertible<py::list, LT>();

    // an answer of the oracle with its proof flag
    py::class_<lean::Certified>(m, "Certified", "An answer of the oracle, a proof if `proved`")
        .def_readonly("value", &lean::Certified::value,
                      "The answer, as CORA's operation would give it")
        .def_readonly("proved", &lean::Certified::proved,
                      "True if the oracle proved the value; else it found no proof");
    py::class_<lean::Vertices>(m, "Vertices", "The vertices V (columns) and an error box E")
        .def_readonly("V", &lean::Vertices::V, "The vertices as columns")
        .def_readonly("E", &lean::Vertices::E, "The box that encloses the error of the vertices");

    py::class_<LI>(m, "Interval", "A box of lean values and the oracle's operations on it")
        .def(py::init<LT, LT>(), "inf"_a, "sup"_a)
        .def(py::init<const cora::Interval &>(), "I"_a, "The exact box of a cora.Interval")
        .def_static(
            "from_arrays",
            [](const py::object &inf, const py::object &sup) {
                return LI::from(host_tensor(inf, true), host_tensor(sup, true));
            },
            "inf"_a, "sup"_a, "CORALean's interval.from_arrays, run by the oracle")
        .def(
            "gather",
            [](const LI &I) {
                // CORA's columns (n, 1) are a box (n), other bounds an interval matrix
                return I.gather().first.size(-1) <= 1 ? I.gather_box() : I.gather_matrix();
            },
            "A cora.Interval; an error if a bound is not a double")
        .def_property_readonly("inf", &LI::inf, "The lower bounds, exact lean values")
        .def_property_readonly("sup", &LI::sup, "The upper bounds, exact lean values")
        .def_static("empty", &LI::empty, "n"_a, "CORALean's interval.empty, run by the oracle")
        .def_static("origin", &LI::origin, "n"_a, "CORALean's interval.origin, run by the oracle")
        .def_static("unbounded", &LI::unbounded, "n"_a,
                    "CORALean's interval.unbounded, run by the oracle")
        .def_static("enclose_points", &LI::enclose_points, "points"_a,
                    "CORALean's interval.enclose_points, run by the oracle")
        .def_static("interval_matrix", &LI::interval_matrix, "c"_a, "r"_a,
                    "CORALean's interval.interval_matrix, run by the oracle")
        .def("abs", &LI::abs, "CORALean's interval.abs, run by the oracle")
        .def("uminus", &LI::uminus, "CORALean's interval.uminus, run by the oracle")
        .def("uplus", &LI::uplus, "CORALean's interval.uplus, run by the oracle")
        .def("sign", &LI::sign, "CORALean's interval.sign, run by the oracle")
        .def("round", &LI::round, "CORALean's interval.round, run by the oracle")
        .def("sqrt", &LI::sqrt, "p"_a = 20, "CORALean's interval.sqrt, run by the oracle")
        // elementary functions of the oracle's interval
        .def("exp", &LI::exp, "p"_a = 20, "CORALean's interval.exp, run by the oracle")
        .def("sin", &LI::sin, "p"_a = 20, "CORALean's interval.sin, run by the oracle")
        .def("cos", &LI::cos, "p"_a = 20, "CORALean's interval.cos, run by the oracle")
        .def("tan", &LI::tan, "p"_a = 20, "CORALean's interval.tan, run by the oracle")
        .def("sinh", &LI::sinh, "p"_a = 20, "CORALean's interval.sinh, run by the oracle")
        .def("cosh", &LI::cosh, "p"_a = 20, "CORALean's interval.cosh, run by the oracle")
        .def("tanh", &LI::tanh, "p"_a = 20, "CORALean's interval.tanh, run by the oracle")
        .def("log", &LI::log, "p"_a = 20, "k"_a = 20, "CORALean's interval.log, run by the oracle")
        .def("asin", &LI::asin, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.asin, run by the oracle")
        .def("acos", &LI::acos, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.acos, run by the oracle")
        .def("atan", &LI::atan, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.atan, run by the oracle")
        .def("asinh", &LI::asinh, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.asinh, run by the oracle")
        .def("acosh", &LI::acosh, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.acosh, run by the oracle")
        .def("atanh", &LI::atanh, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.atanh, run by the oracle")
        // inverse hyperbolic functions and atan2 of the oracle's interval
        .def("atan2", &LI::atan2, "I2"_a, "p"_a = 20, "k"_a = 20,
             "CORALean's interval.atan2, run by the oracle")
        .def("enlarge", &LI::enlarge, "factor"_a, "CORALean's interval.enlarge, run by the oracle")
        .def("power", &LI::power, "exponent"_a, "CORALean's interval.power, run by the oracle")
        .def("rdivide", &LI::rdivide, "I2"_a, "CORALean's interval.rdivide, run by the oracle")
        .def("mrdivide", &LI::mrdivide, "d"_a, "CORALean's interval.mrdivide, run by the oracle")
        .def("plus", &LI::plus, "I2"_a, "CORALean's interval.plus, run by the oracle")
        .def("minus", &LI::minus, "I2"_a, "CORALean's interval.minus, run by the oracle")
        .def("times", &LI::times, "I2"_a, "CORALean's interval.times, run by the oracle")
        .def("unite", &LI::unite, "I2"_a, "CORALean's interval.unite, run by the oracle")
        .def("convex_hull", &LI::convex_hull, "I2"_a,
             "CORALean's interval.convex_hull, run by the oracle")
        .def("mink_diff", &LI::mink_diff, "I2"_a,
             "CORALean's interval.mink_diff, run by the oracle")
        .def("min", &LI::min, "I2"_a, "CORALean's interval.min, run by the oracle")
        .def("max", &LI::max, "I2"_a, "CORALean's interval.max, run by the oracle")
        .def("intersect", &LI::intersect, "I2"_a,
             "CORALean's interval.intersect, run by the oracle")
        .def("enclose", &LI::enclose, "I2"_a, "CORALean's interval.enclose, run by the oracle")
        // set operations of the oracle's interval
        .def("cart_prod", &LI::cart_prod, "I2"_a,
             "CORALean's interval.cart_prod, run by the oracle")
        .def("linear_map", py::overload_cast<const LT &>(&LI::linear_map, py::const_), "M"_a,
             "CORALean's interval.linear_map, run by the oracle")
        .def("linear_map", py::overload_cast<const LI &>(&LI::linear_map, py::const_), "M"_a,
             "CORALean's interval.linear_map, run by the oracle")
        .def("quad_map", &LI::quad_map, "Q"_a, "CORALean's interval.quad_map, run by the oracle")
        .def("le", &LI::le, "I2"_a, "tol"_a = 0.0, "CORALean's interval.le, run by the oracle")
        .def("lt", &LI::lt, "I2"_a, "tol"_a = 0.0, "CORALean's interval.lt, run by the oracle")
        .def("isequal", &LI::isequal, "I2"_a, "tol"_a = 0.0,
             "CORALean's interval.isequal, run by the oracle")
        .def("is_full_dim", &LI::is_full_dim, "tol"_a = 0.0,
             "CORALean's interval.is_full_dim, run by the oracle")
        .def("is_bounded", &LI::is_bounded, "tol"_a = 0.0,
             "CORALean's interval.is_bounded, run by the oracle")
        .def("representsa", &LI::representsa, "type"_a, "tol"_a = 0.0,
             "CORALean's interval.representsa, run by the oracle")
        .def("contains", py::overload_cast<const LI &, double>(&LI::contains, py::const_), "I2"_a,
             "tol"_a = 0.0, "CORALean's interval.contains, run by the oracle")
        // containment and intersection in the oracle
        .def("contains", py::overload_cast<const LZ &, double>(&LI::contains, py::const_), "Z"_a,
             "tol"_a = 0.0, "CORALean's interval.contains, run by the oracle")
        .def("is_intersecting",
             py::overload_cast<const LI &, double>(&LI::is_intersecting, py::const_), "I2"_a,
             "tol"_a = 0.0, "CORALean's interval.is_intersecting, run by the oracle")
        .def("is_intersecting",
             py::overload_cast<const LZ &, double>(&LI::is_intersecting, py::const_), "Z"_a,
             "tol"_a = 0.0, "CORALean's interval.is_intersecting, run by the oracle")
        .def("center", &LI::center, "CORALean's interval.center, run by the oracle")
        .def("rad", &LI::rad, "CORALean's interval.rad, run by the oracle")
        .def("infimum", &LI::infimum, "CORALean's interval.infimum, run by the oracle")
        .def("supremum", &LI::supremum, "CORALean's interval.supremum, run by the oracle")
        .def("radius", &LI::radius, "type"_a = 2, "mode"_a = "ub",
             "CORALean's interval.radius, run by the oracle")
        .def("norm", &LI::norm, "type"_a = 2, "mode"_a = "ub",
             "CORALean's interval.norm, run by the oracle")
        .def("volume", &LI::volume, "CORALean's interval.volume, run by the oracle")
        .def("support_function", &LI::support_function, "dir"_a, "type"_a = "upper",
             "CORALean's interval.support_function, run by the oracle")
        .def("project", &LI::project, "dims"_a, "CORALean's interval.project, run by the oracle")
        // projections in the oracle
        .def("lift", &LI::lift, "N"_a, "dims"_a, "CORALean's interval.lift, run by the oracle")
        .def("project_high_dim", &LI::project_high_dim, "N"_a, "dims"_a,
             "CORALean's interval.project_high_dim, run by the oracle")
        .def("split", &LI::split, "dim"_a, "CORALean's interval.split, run by the oracle")
        .def("partition", &LI::partition, "splits"_a, "ind"_a,
             "CORALean's interval.partition, run by the oracle")
        .def("dirac", &LI::dirac, "n"_a, "CORALean's interval.dirac, run by the oracle")
        .def("boundary_point", &LI::boundary_point, "dir"_a, "start"_a,
             "CORALean's interval.boundary_point, run by the oracle")
        .def("transpose", &LI::transpose, "CORALean's interval.transpose, run by the oracle")
        .def("ctranspose", &LI::ctranspose, "CORALean's interval.ctranspose, run by the oracle")
        .def("prod", &LI::prod, "CORALean's interval.prod, run by the oracle")
        .def("diag", &LI::diag, "CORALean's interval.diag, run by the oracle")
        .def("kron", &LI::kron, "I2"_a, "CORALean's interval.kron, run by the oracle")
        .def("horzcat", &LI::horzcat, "I2"_a, "CORALean's interval.horzcat, run by the oracle")
        .def("vertcat", &LI::vertcat, "I2"_a, "CORALean's interval.vertcat, run by the oracle")
        .def("sum", &LI::sum, "dim"_a, "CORALean's interval.sum, run by the oracle")
        .def("cat", &LI::cat, "I2"_a, "dim"_a, "CORALean's interval.cat, run by the oracle")
        .def("mpower", &LI::mpower, "exponent"_a, "CORALean's interval.mpower, run by the oracle")
        .def("tril", &LI::tril, "K"_a = 0, "CORALean's interval.tril, run by the oracle")
        // triangular parts and reductions
        .def("triu", &LI::triu, "K"_a = 0, "CORALean's interval.triu, run by the oracle")
        .def("reduce", &LI::reduce, "order"_a, "method"_a = "girard",
             "CORALean's interval.reduce, run by the oracle")
        .def("zonotope", &LI::zonotope, "CORALean's interval.zonotope, run by the oracle")
        .def("vertices", &LI::vertices, "CORALean's interval.vertices, run by the oracle");

    using LM = lean::IntervalMatrix;
    py::class_<lean::MatrixVertices>(m, "MatrixVertices",
                                     "The vertex matrices V and an error box E")
        .def_readonly("V", &lean::MatrixVertices::V,
                      "The vertex matrices, one (rows, cols) array each")
        .def_readonly("E", &lean::MatrixVertices::E, "The error box around the vertices");
    py::class_<LM>(m, "IntervalMatrix",
                   "An interval matrix of lean values and the oracle's operations")
        .def(py::init<LI>(), "bounds"_a)
        .def_property_readonly("interval", &LM::interval,
                               "CORALean's intervalMatrix.interval, run by the oracle")
        .def("abs", &LM::abs, "CORALean's intervalMatrix.abs, run by the oracle")
        .def("infimum", &LM::infimum, "CORALean's intervalMatrix.infimum, run by the oracle")
        .def("supremum", &LM::supremum, "CORALean's intervalMatrix.supremum, run by the oracle")
        .def("rad", &LM::rad, "CORALean's intervalMatrix.rad, run by the oracle")
        // the oracle's interval matrix
        .def("plus", &LM::plus, "B"_a, "CORALean's intervalMatrix.plus, run by the oracle")
        .def("representsa", &LM::representsa, "type"_a, "tol"_a = 0.0,
             "CORALean's intervalMatrix.representsa, run by the oracle")
        .def("vertices", &LM::vertices, "CORALean's intervalMatrix.vertices, run by the oracle")
        .def("volume", &LM::volume, "CORALean's intervalMatrix.volume, run by the oracle")
        .def("powers", &LM::powers, "P"_a, "k"_a,
             "CORALean's intervalMatrix.powers, run by the oracle")
        .def("center", &LM::center, "CORALean's intervalMatrix.center, run by the oracle")
        .def("contains", &LM::contains, "M"_a, "tol"_a = 0.0,
             "CORALean's intervalMatrix.contains, run by the oracle")
        .def("exact_square", &LM::exact_square,
             "CORALean's intervalMatrix.exact_square, run by the oracle")
        .def("dependent_terms", &LM::dependent_terms, "r"_a,
             "CORALean's intervalMatrix.dependent_terms, run by the oracle")
        .def("matrix_power", &LM::matrix_power, "exponent"_a,
             "CORALean's intervalMatrix.matrix_power, run by the oracle")
        .def("matmul", &LM::matmul, "B"_a, "CORALean's intervalMatrix.matmul, run by the oracle")
        .def("infinity_norm", &LM::infinity_norm,
             "CORALean's intervalMatrix.infinity_norm, run by the oracle")
        // norms of the oracle's interval matrix
        .def("norm", &LM::norm, "type"_a, "steps"_a = 20,
             "CORALean's intervalMatrix.norm, run by the oracle");

    using LE = lean::EmptySet;
    py::class_<LE>(m, "EmptySet", "The empty set of n dimensions and the oracle's operations on it")
        .def(py::init<int64_t>(), "n"_a)
        .def_property_readonly("dim", &LE::dim, "The number of dimensions n")
        .def_static("empty", &LE::empty, "n"_a, "CORALean's emptyset.empty, run by the oracle")
        .def("intersect", &LE::intersect, "S"_a, "CORALean's emptyset.intersect, run by the oracle")
        .def("plus", &LE::plus, "S"_a, "CORALean's emptyset.plus, run by the oracle")
        .def("convex_hull", py::overload_cast<const LI &>(&LE::convex_hull, py::const_), "I"_a,
             "CORALean's emptyset.convex_hull, run by the oracle")
        .def("convex_hull", py::overload_cast<const LZ &>(&LE::convex_hull, py::const_), "Z"_a,
             "CORALean's emptyset.convex_hull, run by the oracle")
        .def("contains", &LE::contains, "S"_a, "tol"_a = 0.0,
             "CORALean's emptyset.contains, run by the oracle")
        .def("is_intersecting", &LE::is_intersecting, "S"_a, "tol"_a = 0.0,
             "CORALean's emptyset.is_intersecting, run by the oracle")
        .def("isequal", &LE::isequal, "S"_a, "tol"_a = 0.0,
             "CORALean's emptyset.isequal, run by the oracle")
        // predicates of the oracle's empty set
        .def("is_bounded", &LE::is_bounded, "tol"_a = 0.0,
             "CORALean's emptyset.is_bounded, run by the oracle")
        .def("is_full_dim", &LE::is_full_dim, "tol"_a = 0.0,
             "CORALean's emptyset.is_full_dim, run by the oracle")
        .def("center", &LE::center, "The center: None, the set has no point")
        .def("interval", &LE::interval, "CORALean's emptyset.interval, run by the oracle")
        .def("vertices", &LE::vertices, "CORALean's emptyset.vertices, run by the oracle")
        .def("lift", &LE::lift, "N"_a, "dims"_a, "CORALean's emptyset.lift, run by the oracle")
        .def("project", &LE::project, "dims"_a, "CORALean's emptyset.project, run by the oracle")
        .def("project_high_dim", &LE::project_high_dim, "N"_a, "proj"_a,
             "CORALean's emptyset.project_high_dim, run by the oracle")
        .def("radius", &LE::radius, "CORALean's emptyset.radius, run by the oracle")
        .def("volume", &LE::volume, "CORALean's emptyset.volume, run by the oracle")
        .def("complement", &LE::complement, "CORALean's emptyset.complement, run by the oracle");

    py::class_<LZ>(m, "Zonotope",
                   "A nominal zonotope plus an error box, and the oracle's operations")
        .def(py::init([](const Array &c, const Array &G) {
                 return LZ(host_tensor(c, true), host_tensor(G, true));
             }),
             "center"_a, "generators"_a, "An exact zonotope in the current dtype")
        // the oracle's zonotope
        .def(py::init<const Zonotope &>(), "Z"_a, "The exact zonotope of a cora.Zonotope")
        .def("nominal", &LZ::nominal, "c and G with an empty error box")
        .def("error", &LZ::error, "The error box")
        .def_property_readonly("center", &LZ::center, "The nominal center, exact lean values")
        .def_property_readonly("generators", &LZ::generators,
                               "The nominal generators, exact lean values")
        .def("enclosure", &LZ::enclosure, "nominal and error as one zonotope")
        .def("round_to", &LZ::round_to, "dtype"_a, "mode"_a = "nearest",
             "CORALean's zonotope.round_to, run by the oracle")
        .def("linear_map", py::overload_cast<const LT &>(&LZ::linear_map, py::const_), "M"_a,
             "CORALean's zonotope.linear_map, run by the oracle")
        .def("linear_map", py::overload_cast<const LI &>(&LZ::linear_map, py::const_), "M"_a,
             "CORALean's zonotope.linear_map, run by the oracle")
        .def("plus", py::overload_cast<const LZ &>(&LZ::plus, py::const_), "Z2"_a,
             "CORALean's zonotope.plus, run by the oracle")
        .def("plus", py::overload_cast<const LI &>(&LZ::plus, py::const_), "I"_a,
             "CORALean's zonotope.plus, run by the oracle")
        .def("linear_combination", &LZ::linear_combination, "Z2"_a,
             "CORALean's zonotope.linear_combination, run by the oracle")
        // sums and reductions in the oracle
        .def("exact_plus", &LZ::exact_plus, "Z2"_a, "k"_a,
             "CORALean's zonotope.exact_plus, run by the oracle")
        .def("reduce", &LZ::reduce, "order"_a, "method"_a = "girard",
             "CORALean's zonotope.reduce, run by the oracle")
        .def("abs", &LZ::abs, "CORALean's zonotope.abs, run by the oracle")
        .def("intersect", &LZ::intersect, "Z2"_a,
             "CORALean's zonotope.intersect, run by the oracle")
        .def("convex_hull", &LZ::convex_hull, "Z2"_a,
             "CORALean's zonotope.convex_hull, run by the oracle")
        .def("enclose", &LZ::enclose, "Z2"_a, "CORALean's zonotope.enclose, run by the oracle")
        .def("cart_prod", &LZ::cart_prod, "Z2"_a,
             "CORALean's zonotope.cart_prod, run by the oracle")
        .def("compact", &LZ::compact, "method"_a = "zeros", "tol"_a = 0.0,
             "CORALean's zonotope.compact, run by the oracle")
        .def("intersect_strip", &LZ::intersect_strip, "C"_a, "phi"_a, "y"_a, "Lambda"_a,
             "CORALean's zonotope.intersect_strip, run by the oracle")
        .def("quad_map", &LZ::quad_map, "Q"_a, "CORALean's zonotope.quad_map, run by the oracle")
        .def("cub_map", &LZ::cub_map, "T"_a, "CORALean's zonotope.cub_map, run by the oracle")
        .def_static("enclose_many", &LZ::enclose_many, "Zs"_a, "direction"_a, "p"_a = 20,
                    "CORALean's zonotope.enclose_many, run by the oracle")
        // enclosures of points and sets in the oracle
        .def_static("enclose_points", &LZ::enclose_points, "points"_a, "U"_a,
                    "method"_a = "stursberg",
                    "CORALean's zonotope.enclose_points, run by the oracle")
        .def_static("filter_out", &LZ::filter_out, "Zs"_a,
                    "CORALean's zonotope.filter_out, run by the oracle")
        .def_static("origin", &LZ::origin, "n"_a, "CORALean's zonotope.origin, run by the oracle")
        .def("project", &LZ::project, "dims"_a, "CORALean's zonotope.project, run by the oracle")
        .def("lift", &LZ::lift, "N"_a, "dims"_a, "CORALean's zonotope.lift, run by the oracle")
        .def("project_high_dim", &LZ::project_high_dim, "N"_a, "dims"_a,
             "CORALean's zonotope.project_high_dim, run by the oracle")
        .def("rotate", &LZ::rotate, "p"_a, "i"_a, "j"_a, "angle"_a,
             "CORALean's zonotope.rotate, run by the oracle")
        .def("split", &LZ::split, "gen"_a, "CORALean's zonotope.split, run by the oracle")
        .def("split_first_gen", &LZ::split_first_gen,
             "CORALean's zonotope.split_first_gen, run by the oracle")
        .def("split_longest_gen", &LZ::split_longest_gen,
             "CORALean's zonotope.split_longest_gen, run by the oracle")
        .def("constr_sat", &LZ::constr_sat, "C"_a, "d"_a,
             "CORALean's zonotope.constr_sat, run by the oracle")
        // predicates of the oracle's zonotope
        .def("is_bounded", &LZ::is_bounded, "tol"_a = 0.0,
             "CORALean's zonotope.is_bounded, run by the oracle")
        .def("is_full_dim", &LZ::is_full_dim, "tol"_a = 0.0,
             "CORALean's zonotope.is_full_dim, run by the oracle")
        .def("isequal", &LZ::isequal, "Z2"_a, "tol"_a = 0.0,
             "CORALean's zonotope.isequal, run by the oracle")
        .def("representsa", &LZ::representsa, "type"_a, "tol"_a = 0.0,
             "CORALean's zonotope.representsa, run by the oracle")
        .def("contains", &LZ::contains, "Z2"_a, "tol"_a = 0.0,
             "CORALean's zonotope.contains, run by the oracle")
        .def("is_intersecting", &LZ::is_intersecting, "Z2"_a, "tol"_a = 0.0,
             "CORALean's zonotope.is_intersecting, run by the oracle")
        .def("norm", &LZ::norm, "type"_a = 2, "mode"_a = "ub",
             "CORALean's zonotope.norm, run by the oracle")
        .def("support_function", &LZ::support_function, "dir"_a, "type"_a = "upper",
             "CORALean's zonotope.support_function, run by the oracle")
        .def("radius", &LZ::radius, "k"_a = 20, "CORALean's zonotope.radius, run by the oracle")
        .def("minnorm", &LZ::minnorm, "p"_a = 20, "CORALean's zonotope.minnorm, run by the oracle")
        .def("generator_length", &LZ::generator_length, "k"_a = 20,
             "CORALean's zonotope.generator_length, run by the oracle")
        // dominant directions in the oracle
        .def("dominant_directions", py::overload_cast<>(&LZ::dominant_directions, py::const_),
             "CORALean's zonotope.dominant_directions, run by the oracle")
        .def("dominant_directions",
             py::overload_cast<int, int>(&LZ::dominant_directions, py::const_), "filter_length1"_a,
             "filter_length2"_a, "CORALean's zonotope.dominant_directions, run by the oracle")
        .def("vertices", &LZ::vertices, "CORALean's zonotope.vertices, run by the oracle")
        .def("interval", &LZ::interval, "CORALean's zonotope.interval, run by the oracle")
        .def(
            "gather", [](const LZ &Z) { return Z.gather(); },
            "(cora.Zonotope, cora.Interval): the nominal part and the error, exactly");
    // the layers ("linear", W, b), ("relu",), ("leakyRelu", a), ("sigmoid",), ("tanh",) in order
    m.def(
        "evaluate_network",
        [](const py::object &layers, const LZ &Z, const std::string &poly_method) {
            const py::list items(layers); // any sequence of tuples
            std::vector<lean::NnLayer> out;
            out.reserve(items.size());
            for (const py::handle &item : items) {
                const py::tuple layer = py::cast<py::tuple>(item);
                const std::string kind = py::cast<std::string>(layer[0]);
                // the layer of the name, with its weights or its slope
                if (kind == "linear")
                    out.push_back(
                        lean::NnLayer::linear(tensor_of(layer[1], "W"), tensor_of(layer[2], "b")));
                else if (kind == "relu")
                    out.push_back(lean::NnLayer::relu());
                else if (kind == "leakyRelu")
                    out.push_back(lean::NnLayer::leaky_relu(py::cast<double>(layer[1])));
                else if (kind == "sigmoid")
                    out.push_back(lean::NnLayer::sigmoid());
                else if (kind == "tanh")
                    out.push_back(lean::NnLayer::tanh());
                else
                    CORA_FAIL(Error::wrong_value, "evaluate_network: unknown layer " + kind);
            }
            // nnLayer.evaluateZonotope per layer at the poly_method
            return lean::evaluate_network(out, Z, poly_method);
        },
        "layers"_a, "Z"_a, "poly_method"_a = "singh",
        "CORALean's neuralNetwork.evaluate on the zonotope (nnLayer.evaluateZonotope per layer)");

    py::class_<lean::Fullspace>(m, "Fullspace", "The whole space R^n and the oracle's operations")
        .def(py::init<int64_t>(), "n"_a)
        .def(py::init<const cora::Fullspace &>(), "F"_a, "The whole space of a cora.Fullspace")
        .def_property_readonly("dim", &lean::Fullspace::dim, "The number of dimensions n")
        .def_static("inf", &lean::Fullspace::inf, "n"_a,
                    "CORALean's fullspace.inf, run by the oracle")
        .def("box", &lean::Fullspace::box, "CORALean's fullspace.box, run by the oracle")
        .def("interval", &lean::Fullspace::interval,
             "CORALean's fullspace.interval, run by the oracle")
        // the oracle's full space
        .def("intersect",
             py::overload_cast<const lean::Fullspace &>(&lean::Fullspace::intersect, py::const_),
             "F2"_a, "CORALean's fullspace.intersect, run by the oracle",
             "CORALean's fullspace.intersect, run by the oracle")
        .def("intersect", py::overload_cast<const LI &>(&lean::Fullspace::intersect, py::const_),
             "I"_a, "CORALean's fullspace.intersect with a box, run by the oracle")
        .def("plus", &lean::Fullspace::plus, "F2"_a, "CORALean's fullspace.plus, run by the oracle")
        .def("convex_hull", &lean::Fullspace::convex_hull, "F2"_a,
             "CORALean's fullspace.convex_hull, run by the oracle")
        .def("contains", &lean::Fullspace::contains, "I"_a,
             "CORALean's fullspace.contains, run by the oracle")
        .def("is_intersecting", &lean::Fullspace::is_intersecting, "I"_a,
             "CORALean's fullspace.is_intersecting, run by the oracle")
        .def("isequal", &lean::Fullspace::isequal, "F2"_a, "tol"_a = 0.0,
             "CORALean's fullspace.isequal, run by the oracle")
        .def("is_bounded", &lean::Fullspace::is_bounded,
             "CORALean's fullspace.is_bounded, run by the oracle")
        .def("is_full_dim", &lean::Fullspace::is_full_dim,
             "CORALean's fullspace.is_full_dim, run by the oracle")
        .def("center", &lean::Fullspace::center, "CORALean's fullspace.center, run by the oracle")
        // enclosures and lifts of the oracle's full space
        .def_static("enclose_points", &lean::Fullspace::enclose_points, "points"_a,
                    "CORALean's fullspace.enclose_points, run by the oracle")
        .def("lift", &lean::Fullspace::lift, "N"_a, "dims"_a,
             "CORALean's fullspace.lift, run by the oracle")
        .def("project", &lean::Fullspace::project, "dims"_a,
             "CORALean's fullspace.project, run by the oracle")
        .def("project_high_dim", &lean::Fullspace::project_high_dim, "N"_a, "proj"_a,
             "CORALean's fullspace.project_high_dim, run by the oracle")
        .def("radius", &lean::Fullspace::radius, "CORALean's fullspace.radius, run by the oracle")
        .def("volume", &lean::Fullspace::volume, "CORALean's fullspace.volume, run by the oracle")
        .def("complement", &lean::Fullspace::complement,
             "CORALean's fullspace.complement, run by the oracle");

    py::class_<lean::ReachSet>(m, "ReachSet", "The reachable sets: lists of lean zonotopes")
        .def_readonly("time_interval", &lean::ReachSet::time_interval,
                      "The zonotopes that enclose the reachable set of each time interval")
        .def_readonly("time_point", &lean::ReachSet::time_point,
                      "The zonotopes that enclose the reachable set at each time point");

    py::class_<lean::LinearSys>(m, "LinearSys", "The linear system x' = A x, reached by CORALean")
        .def(py::init([](const Array &A) { return lean::LinearSys(host_tensor(A, true)); }),
             py::arg("A"))
        // reach in the oracle
        .def(
            "reach",
            [](const lean::LinearSys &sys, const lean::Zonotope &initial_set, double t_final,
               const py::kwargs &kwargs) {
                py::dict rest;
                for (const auto &item : kwargs) rest[item.first] = item.second;
                alg::Standard standard;
                standard.zonotope_order = 10;
                const alg::Standard a = fill(standard, rest);
                refuse_leftovers(rest, field_names<alg::Standard>(), "lean reach");
                return sys.reach(initial_set, t_final, a);
            },
            py::arg("initial_set"), py::arg("t_final"),
            "reach(initial_set=X0, t_final=T, time_step=dt, taylor_terms=10, zonotope_order=10)");
    // the factor bounds of the constraints of NeuralNetwork.verify
    m.def(
        "fourier_motzkin_bounds",
        [tensor](const py::object &C, const py::object &d, int64_t k) {
            return lean::fourier_motzkin_bounds(tensor(C), tensor(d), k);
        },
        "C"_a, "d"_a, "k"_a,
        "CORALean's conZonotope.fourierMotzkinBounds: the factor box of {x in [-1, 1]^q | C x <= "
        "d} after k passes of Koller et al., ICLR 2026, Prop. 3");
}

} // namespace


// Training ----------------------------------------------------------------------------------------

#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): reinforcement learning is written on torch tensors
/// The agents and environments of reinforcement learning (bindings_rl.cpp).
void bind_rl(py::module_ &m);
#endif

/// std::ostream into Python's sys.stdout (the table of train's losses while it runs).
class PyStdout : public std::streambuf {
  protected:
    int_type overflow(int_type c) override {
        const py::gil_scoped_acquire acquire;
        if (c != traits_type::eof())
            py::module_::import("sys").attr("stdout").attr("write")(std::string(1, char(c)));
        return c;
    }
    std::streamsize xsputn(const char *s, std::streamsize n) override {
        const py::gil_scoped_acquire acquire;
        py::module_::import("sys").attr("stdout").attr("write")(std::string(s, size_t(n)));
        return n;
    }
};

/// The objective of the keyword `loss`: 'mse', 'softmax+log' or a function of (t, c, G).
Objective objective_from(const py::object &loss) {
    if (py::isinstance<py::str>(loss)) return objective_of(loss.cast<std::string>());
    py::function f = py::reinterpret_borrow<py::function>(loss);
    return Objective::function([f](const Tensor &t, const Tensor &c, const Tensor &G) {
        const py::gil_scoped_acquire acquire; // training runs without the GIL (autograd's engine)
        const py::object out = f(values(t), values(c), G.defined() ? values(G) : py::none());
        return tensor_of(out, "the loss function's result");
    });
}

/// The options of the keywords: those of the method of that name, and the trainer's. Every keyword
/// is read by one of them or refused.
struct TrainKeywords {
    MethodOptions method;
    TrainOptions train;
};

TrainKeywords train_keywords(const std::string &method_name_, const py::kwargs &kwargs,
                             bool trainer) {
    TrainKeywords out{method_of(method_name_), {}};
    std::set<std::string> used;
    const auto take = [&](const char *name) -> std::optional<py::object> {
        for (const auto &item : kwargs)
            if (item.first.cast<std::string>() == name) {
                used.insert(name);
                return py::reinterpret_borrow<py::object>(item.second);
            }
        return std::nullopt;
    };
    const auto number = [&](const char *name, auto &field) {
        if (auto v = take(name)) field = v->cast<std::remove_reference_t<decltype(field)>>();
    };
    // the method's
    std::visit(
        [&](auto &o) {
            using T = std::decay_t<decltype(o)>;
            if (auto v = take("loss")) o.objective = objective_from(*v);
            if constexpr (!std::is_same_v<T, PointOptions>) {
                number("noise", o.perturbation.noise);
                if (auto v = take("input_space_inf"))
                    o.perturbation.input_inf = tensor_of(*v, "input_space_inf");
                if (auto v = take("input_space_sup"))
                    o.perturbation.input_sup = tensor_of(*v, "input_space_sup");
            }
            // the set-based options
            if constexpr (std::is_same_v<T, SetOptions>) {
                number("tau", o.tau);
                if (auto v = take("volume_heuristic"))
                    o.volume_heuristic = volume_heuristic_of(v->cast<std::string>());
                if (auto v = take("init_gens")) o.init_gens = init_gens_of(v->cast<std::string>());
                number("num_init_gens", o.num_init_gens);
                number("num_approx_err", o.num_approx_err);
                number("poly_method", o.poly_method);
                number("approx_error_order", o.approx_error_order);
                number("interval_center", o.interval_center);
                // the switches of the backward passes
                number("custom_backward", o.custom_backward);
                number("exact_backprop", o.exact_backprop);
            }
            if constexpr (std::is_same_v<T, GowalOptions>) {
                number("kappa", o.kappa);
                number("custom_backward", o.custom_backward);
            }
            // the options of the attack
            if constexpr (std::is_same_v<T, MadryOptions> || std::is_same_v<T, TradesOptions> ||
                          std::is_same_v<T, SabrOptions>) {
                number("pgd_iterations", o.pgd.iterations);
                number("pgd_stepsize", o.pgd.stepsize);
                number("pgd_stepsize_decay", o.pgd.decay);
                number("pgd_stepsize_decay_iter", o.pgd.decay_at);
            }
            // the weight of the clean loss
            if constexpr (std::is_same_v<T, TradesOptions> || std::is_same_v<T, SabrOptions>) {
                number("lambda_", o.lambda);
                number("lambda", o.lambda);
            }
            if constexpr (std::is_same_v<T, SabrOptions>)
                number("custom_backward", o.custom_backward);
            if constexpr (!std::is_same_v<T, PointOptions> && !std::is_same_v<T, GowalOptions>)
                number("seed", o.seed);
        },
        out.method);
    // the trainer's
    if (trainer) {
        TrainOptions &t = out.train;
        if (auto v = take("optim")) {
            if (py::isinstance<py::str>(*v)) {
                const std::string name = v->cast<std::string>();
                t.optim = name == "sgd" ? OptimizerOptions::sgd() : OptimizerOptions::adam();
            } else {
                t.optim = v->cast<OptimizerOptions>();
            }
        }
        // the options of the training loop
        number("max_epoch", t.max_epoch);
        number("mini_batch_size", t.mini_batch_size);
        number("shuffle", t.shuffle);
        number("lr_decay", t.lr_decay);
        number("lr_decay_epoch", t.lr_decay_epoch);
        number("grad_threshold", t.grad_threshold);
        number("warm_up", t.warm_up);
        number("ramp_up", t.ramp_up);
        number("val_freq", t.val_freq);
        number("print_freq", t.print_freq);
        number("early_stop", t.early_stop);
        number("seed", t.seed);
        number("device", t.device);
        // one seed for the batches and the random starts
        std::visit(
            [&](auto &o) {
                using T = std::decay_t<decltype(o)>;
                if constexpr (!std::is_same_v<T, PointOptions> && !std::is_same_v<T, GowalOptions>)
                    o.seed = t.seed;
            },
            out.method);
    }
    for (const auto &item : kwargs) {
        // every other keyword is an error, not ignored
        const std::string name = item.first.cast<std::string>();
        if (!used.count(name))
            CORA_FAIL(Error::wrong_field_value,
                      "train: the method '" + method_name_ + "' has no option '" + name + "'");
    }
    return out;
}

py::dict history_dict(const TrainHistory &h) {
    py::dict d;
    // the history as lists of numbers
    d["center"] = h.center;
    d["vol"] = h.vol;
    d["train"] = h.train;
    d["iter_scale"] = h.iter_scale;
    d["val_center"] = h.val_center;
    d["val_vol"] = h.val_vol;
    d["val_total"] = h.val_total;
    d["val_iter"] = h.val_iter;
    d["train_time"] = h.train_time;
    d["stopped_early"] = h.stopped_early;
    return d;
}

void bind_train(py::module_ &m) {
    py::class_<OptimizerOptions>(m, "OptimizerOptions",
                                 "CORA's nnSGDOptimizer / nnAdamOptimizer, on torch's SGD and Adam")
        .def_static("adam", &OptimizerOptions::adam, py::arg("lr") = 1e-3, py::arg("beta1") = 0.9,
                    py::arg("beta2") = 0.999,
                    py::arg("epsilon") = 1e-8, // NOLINT(tolerance): Adam's hyperparameter
                    py::arg("lambda_") = 0.0, py::arg("amsgrad") = false,
                    "nnAdamOptimizer; lambda_ is the L2 weight decay")
        .def_static("sgd", &OptimizerOptions::sgd, py::arg("lr") = 1e-3, py::arg("momentum") = 0.9,
                    py::arg("lambda_") = 0.0, "nnSGDOptimizer; lambda_ is the L2 weight decay")
        .def_readwrite("lr", &OptimizerOptions::lr, "The learning rate")
        .def("__repr__", &OptimizerOptions::print);
    // the network's method, next to evaluate
    py::object cls = m.attr("NeuralNetwork");
    // the weights of a dense network, to read what training made of them
    const py::object property = py::module_::import("builtins").attr("property");
    cls.attr("layers") = property(py::cpp_function(
        [](const NeuralNetwork &nn) {
            py::list out;
            for (const NeuralNetwork::Layer &layer : nn.layers())
                out.append(py::make_tuple(values(layer.W), values(layer.b)));
            return out;
        },
        py::is_method(cls)));
    // the activations of the layers, as names
    cls.attr("activations") = property(py::cpp_function(
        [](const NeuralNetwork &nn) {
            static const char *names[] = {
                "identity", "relu",       "sigmoid",  "tanh",  "square",        "sign",
                "exp",      "reciprocal", "product",  "floor", "cube",          "inverse",
                "sin",      "cos",        "softplus", "root",  "inv_sqrt_root", "group_sort"};
            std::vector<std::string> out;
            for (const Activation a : nn.activations()) out.emplace_back(names[int(a)]);
            return out;
        },
        py::is_method(cls)));
    cls.attr("train") = py::cpp_function(
        [](const NeuralNetwork &nn, const py::object &x, const py::object &t,
           const py::object &val_x, const py::object &val_t, const std::string &method,
           bool verbose, const py::kwargs &kwargs) {
            const TrainKeywords k = train_keywords(method, kwargs, true);
            PyStdout buffer;
            std::ostream stream(&buffer);
            // the arrays; autograd's engine then runs without the GIL (callbacks take it back)
            const Tensor tx = point_of(x, "x"), tt = point_of(t, "t");
            const Tensor tvx = val_x.is_none() ? Tensor() : point_of(val_x, "val_x");
            const Tensor tvt = val_t.is_none() ? Tensor() : point_of(val_t, "val_t");
            std::optional<TrainResult> result;
            {
                const py::gil_scoped_release release;
                result =
                    train(nn, tx, tt, tvx, tvt, k.method, k.train, verbose ? &stream : nullptr);
            }
            // the trained network and the losses, back in Python
            const TrainResult &r = *result;
            return py::make_tuple(r.network, history_dict(r.loss));
        },
        py::name("train"), py::is_method(cls), py::arg("x"), py::arg("t"),
        py::arg("val_x") = py::none(), py::arg("val_t") = py::none(), py::arg("method") = "point",
        py::arg("verbose") = false,
        "Trains the network (CORA's train, on torch's autograd; the network is not changed): x (N, "
        "in), "
        "t (N, out) rows on the torch backend; returns (trained network, losses). method: 'point', "
        "'set', 'madry', 'gowal', 'trades' or 'sabr'; the keywords are the options of that method "
        "(loss='mse'|'softmax+log'|a function of (t, c, G), noise, input_space_inf/sup, tau, "
        "volume_heuristic, init_gens, num_init_gens, num_approx_err, poly_method, "
        "approx_error_order, "
        "interval_center, custom_backward, exact_backprop, pgd_iterations, pgd_stepsize, "
        "pgd_stepsize_decay, pgd_stepsize_decay_iter, kappa, lambda_) and of the trainer (optim, "
        "max_epoch, mini_batch_size, shuffle, lr_decay, lr_decay_epoch, grad_threshold, warm_up, "
        "ramp_up, val_freq, print_freq, early_stop, seed, device)");
#ifdef CORACPP_TORCH // NOLINT(backend): the losses exist only with libtorch
    // the losses, for the user's own loop
    py::class_<Loss, std::shared_ptr<Loss>>(
        m, "Loss", "A training method as a loss of (network, x, t): total, center, vol")
        .def(
            "__call__",
            [](Loss &loss, const NeuralNetwork &net, const py::object &x, const py::object &t) {
                const LossValue v = loss(net, point_of(x, "x"), point_of(t, "t"));
                return py::make_tuple(values(v.total), values(v.center), values(v.vol));
            },
            py::arg("network"), py::arg("x"), py::arg("t"),
            "The scalars (total, center, vol) of the batch, differentiable in the network's "
            "weights")
        .def(
            "at_points",
            [](const Loss &loss, const NeuralNetwork &net, const py::object &x,
               const py::object &t) {
                // the loss at points, without the sets
                return values(loss.at_points(net, point_of(x, "x"), point_of(t, "t")));
            },
            py::arg("network"), py::arg("x"), py::arg("t"), "The objective at points (validation)")
        .def("set_progress", &Loss::set_progress, py::arg("scale"),
             "The progress of the noise's ramp-up in [0, 1]");
    m.def(
        "make_loss",
        [](const std::string &method, const py::kwargs &kwargs) {
            const TrainKeywords k = train_keywords(method, kwargs, false);
            return std::shared_ptr<Loss>(make_loss(k.method));
        },
        py::arg("method") = "point",
        "The loss of a training method ('point', 'set', 'madry', 'gowal', 'trades', 'sabr') with "
        "its "
        "options as keywords (see NeuralNetwork.train)");
    // CORA's backward passes as custom autograd functions
    m.def(
        "evaluate_zonotope_batch_custom",
        [](const NeuralNetwork &nn, const py::object &c, const py::object &G, double num_approx_err,
           const std::string &poly_method, const std::string &approx_error_order, bool exact) {
            ZonotopeBatchOptions o;
            o.num_approx_err = num_approx_err;
            o.poly_method = poly_method;
            o.approx_error_order = approx_error_order;
            const ZonotopeBatch Y =
                evaluate_zonotope_batch_custom(nn, point_of(c, "c"), tensor_of(G, "G"), o, exact);
            // the output zonotope: center, generators and the radius of the errors
            return py::make_tuple(values(Y.c), values(Y.G),
                                  Y.dr.defined() ? values(Y.dr) : py::none());
        },
        py::arg("network"), py::arg("c"), py::arg("G"),
        py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
        py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
        py::arg("exact") = true,
        "network.evaluate_zonotope_batch with the backward pass of CORA's backpropZonotopeBatch "
        "(custom autograd function; the weights' gradients too)");
    m.def(
        "evaluate_interval_batch_custom",
        [](const NeuralNetwork &nn, const py::object &l, const py::object &u) {
            // the output box, as arrays
            const auto [lo, hi] =
                evaluate_interval_batch_custom(nn, point_of(l, "l"), point_of(u, "u"));
            return py::make_tuple(values(lo), values(hi));
        },
        py::arg("network"), py::arg("l"), py::arg("u"),
        "The output box of the network over the boxes [l, u] (interval arithmetic) with the "
        "backward "
        "pass of CORA's backpropIntervalBatch (custom autograd function; the weights' gradients "
        "too)");
#endif
}


// ===========================================  MAIN  =========================================== //

PYBIND11_MODULE(_cora, m) {
    m.doc() = "CORA.cpp: set-based computing on Eigen (numpy), and on libtorch (torch) when built "
              "with it";

    py::class_<cora::Rng>(m, "Rng", "Random numbers; a seed makes a draw repeatable.")
        .def(py::init<uint64_t>(), py::arg("seed") = 0)
        .def(
            "uniform",
            [](cora::Rng &rng, py::ssize_t count, double low, double high) {
                py::array_t<double> out(count);
                rng.uniform(out.mutable_data(), std::size_t(count), low, high);
                return out;
            },
            py::arg("count"), py::arg("low") = 0.0, py::arg("high") = 1.0,
            "count numbers of U[low, high), the stream of the C++ Rng::uniform")
        // the normal draws of the same stream
        .def(
            "normal",
            [](cora::Rng &rng, py::ssize_t count, double scale) {
                py::array_t<double> out(count);
                rng.normal(out.mutable_data(), std::size_t(count), scale);
                return out;
            },
            py::arg("count"), py::arg("scale") = 1.0,
            "count numbers of scale N(0, 1), the stream of the C++ Rng::normal");
#ifdef CORACPP_PYTHON_TORCH
    m.attr("has_torch") = true;
#else
    m.attr("has_torch") = false;
    set_default_backend(
        "eigen"); // the Python package has no torch tensors, whatever the library has
#endif
    m.def("_warn", &warn, py::arg("identifier"), py::arg("message"),
          "Hands a warning to the hook (for the tests of the hook)");

    bind_errors(m);
    bind_settings(m);
    configure_threads(); // the pools, before torch or numpy start any work
    bind_cont_set(m);
    bind_interval(m);
    bind_empty_set(m);
    bind_fullspace(m);
    bind_zonotope(m);
    bind_con_zonotope(m);
    bind_zono_bundle(m);
    bind_polytope(m);
    bind_polygon(m);
    bind_ellipsoid(m);
    bind_capsule(m);
    bind_poly_zonotope(m);
    bind_con_poly_zono(m);
    bind_mat_exp(m);
    bind_mat_zonotope(m);
    // the operators, the problems and the systems
    bind_operators(m);
    bind_problems(m);
    bind_linear_sys(m);
    bind_nonlinear_sys(m);
    bind_nonlinear_sys_dt(m);
    bind_conformance(m);
    bind_identification(m);
    bind_level_set(m);
    bind_taylm(m);
    bind_nonlin_das_sys(m);
    bind_lin_param_sys(m);
    bind_neural_network(m);
    bind_train(m);
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): reinforcement learning needs torch tensors
    bind_rl(m);
#endif
    bind_verify(m);
    bind_plot(m);
    bind_specification(m);
    bind_stl_interval(m);
    bind_stl(m);
    bind_hybrid(m);
    // the oracle and the other modules
    bind_lean(m);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
