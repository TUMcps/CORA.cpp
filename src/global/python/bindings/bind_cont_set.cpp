// bind_cont_set - the Python binding of cont set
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

} // namespace


// ===========================================  MAIN  =========================================== //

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

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
