// bind_operators - the Python binding of operators
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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
        if (const std::optional<Tensor> M = as_tensor(o)) {
            return map(A, M->ndim() == 1 ? M->expand_dims(-2) : *M);
        }
        return not_implemented();
    });
    set("__matmul__", [map](const T &A, const py::object &o) -> py::object {
        if (const std::optional<Tensor> M = as_tensor(o)) {
            return map(A, M->ndim() == 1 ? M->expand_dims(-2) : M->matrix_transpose());
        }
        return not_implemented();
    });
    // a number from either side; an array or a set is a mistake for @
    const auto product = [scale, name](const T &A, const py::object &o) -> py::object {
        if (is_number(o)) {
            return scale(A, py::cast<double>(o));
        }
        if (as_tensor(o) || py::isinstance<ContSet>(o)) {
            aux_star_refused(name);
        }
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
    if (is_number(o)) {
        return Tensor::from_data(
            std::vector<double>(static_cast<std::size_t>(n), py::cast<double>(o)), Shape{n});
    }
    if (as_tensor(o)) {
        return point_of(o, what);
    }
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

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
        if (py::isinstance<Polytope>(o)) {
            return py::cast(A.plus(py::cast<Polytope>(o)));
        }
        if (py::isinstance<Interval>(o)) {
            return py::cast(A.plus(py::cast<Interval>(o)));
        }
        // a point (..., n) as it is, a number on every coordinate
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A.plus(*v));
        }
        return not_implemented();
    };
    // the sum is commutative; the difference only shifts
    method(P, "__add__", polytope_sum);
    method(P, "__radd__", polytope_sum);
    method(P, "__sub__", [](const Polytope &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A.minus(*v));
        }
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
        if (py::isinstance<Polygon>(o)) {
            return py::cast(A.plus(py::cast<Polygon>(o)));
        }
        if (const auto v = aux_shift_of(o, 2, "the point")) {
            return py::cast(A.plus(*v));
        }
        return not_implemented();
    };
    method(PG, "__add__", polygon_sum);
    method(PG, "__radd__", polygon_sum);
    method(PG, "__sub__", [](const Polygon &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, 2, "the point")) {
            return object_of(A.minus(*v));
        }
        return not_implemented();
    });
    bind_products<Polygon>(
        PG, "Polygon", [](const Polygon &A, const Tensor &M) { return object_of(A.linear_map(M)); },
        aux_scaled<Polygon>);

    // ConZonotope: a point shifts it, a matrix or number maps it
    const auto con_zonotope_sum = [](const ConZonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A + *v);
        }
        return not_implemented();
    };
    method(CZ, "__add__", con_zonotope_sum);
    method(CZ, "__radd__", con_zonotope_sum);
    method(CZ, "__sub__", [](const ConZonotope &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A - *v);
        }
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
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A.plus(*v));
        }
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
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A + *v);
        }
        return not_implemented();
    };
    method(Z, "__add__", zonotope_sum);
    method(Z, "__radd__", zonotope_sum);
    method(Z, "__sub__", [](const Zonotope &A, const py::object &o) -> py::object {
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A - *v);
        }
        return not_implemented();
    });
    method(Z, "__neg__", [](const Zonotope &A) { return -A; });
    // M @ Z maps, Z @ M is the points times M (matmul_right), a number scales
    bind_products<Zonotope>(
        Z, "Zonotope", [](const Zonotope &A, const Tensor &M) { return py::cast(M * A); },
        [](const Zonotope &A, double s) { return py::cast(s * A); });
    // a matrix zonotope times a matrix zonotope, a zonotope or a matrix
    method(Z, "__matmul__", [](const Zonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<Zonotope>(o)) {
            return py::cast(A.matmul(py::cast<Zonotope>(o)));
        }
        // a 1-D array is the column vector of the product
        if (const std::optional<Tensor> M = as_tensor(o)) {
            return py::cast(A.matmul_right(M->ndim() == 1 ? M->expand_dims(-1) : *M));
        }
        return not_implemented();
    });
    method(Z, "__pow__", [](const Zonotope &A, int64_t k) { return mat_exp::matrix_power(A, k); });

    // Interval: an array is a point (..., n) or a matrix (..., r, c) as it is, not a column
    const auto array_of = [](const py::object &o) -> std::optional<Tensor> {
        if (!as_tensor(o)) {
            return std::nullopt;
        }
        return point_of(o, "the operand");
    };
    const auto interval_sum = [array_of](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (is_number(o)) {
            return py::cast(A + py::cast<double>(o));
        }
        if (const std::optional<Tensor> v = array_of(o)) {
            return py::cast(A + *v);
        }
        return not_implemented();
    };
    method(I, "__add__", interval_sum);
    method(I, "__radd__", interval_sum);
    // an interval, a number or a matrix subtracted
    method(I, "__sub__", [array_of](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) {
            return py::cast(A - py::cast<Interval>(o));
        }
        if (is_number(o)) {
            return py::cast(A + -py::cast<double>(o));
        }
        if (const std::optional<Tensor> v = array_of(o)) {
            return py::cast(A - *v);
        }
        return not_implemented();
    });
    method(I, "__rsub__", [array_of](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o)) {
            return py::cast(-A + py::cast<double>(o));
        }
        if (const std::optional<Tensor> v = array_of(o)) {
            return py::cast(*v - A);
        }
        return not_implemented();
    });
    method(I, "__truediv__", [](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o)) {
            return py::cast(A / py::cast<double>(o));
        }
        return not_implemented();
    });
    // a number or a matrix divided by an interval
    method(I, "__rtruediv__", [](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o) || as_tensor(o)) {
            return py::cast(Interval::rdivide(operand(A, o, "the numerator"), A));
        }
        return not_implemented();
    });
    method(I, "__pow__", [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) {
            return py::cast(A.power(py::cast<Interval>(o)));
        }
        if (is_number(o)) {
            return py::cast(A.power(py::cast<double>(o)));
        }
        if (as_tensor(o)) {
            return py::cast(A.power(point_of(o, "the exponent")));
        }
        return not_implemented();
    });
    method(I, "__rpow__", [](const Interval &A, const py::object &o) -> py::object {
        if (is_number(o) || as_tensor(o)) {
            return py::cast(Interval::power(operand(A, o, "the base"), A));
        }
        return not_implemented();
    });
    method(I, "__le__", [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) {
            return py::cast(A <= py::cast<Interval>(o));
        }
        return not_implemented();
    });
    // comparison with another interval
    method(I, "__lt__", [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Interval>(o)) {
            return py::cast(A < py::cast<Interval>(o));
        }
        return not_implemented();
    });
    method(I, "__neg__", [](const Interval &A) { return -A; });
    method(I, "__pos__", [](const Interval &A) { return +A; });
    // an interval matrix times a matrix, an interval matrix or a set (the interval product)
    bind_products<Interval>(
        I, "Interval", [](const Interval &A, const Tensor &M) { return py::cast(M * A); },
        [](const Interval &A, double s) { return py::cast(s * A); });
    const auto interval_map = [](const Interval &A, const py::object &o) -> py::object {
        if (py::isinstance<Zonotope>(o)) {
            return py::cast(A * py::cast<Zonotope>(o));
        }
        // the products of an interval matrix
        if (py::isinstance<Interval>(o)) {
            return py::cast(A.matmul(py::cast<Interval>(o)));
        }
        if (py::isinstance<EmptySet>(o)) {
            return py::cast(py::cast<EmptySet>(o).linear_map(A));
        }
        // a 1-D array is the column vector of the product
        if (const std::optional<Tensor> M = as_tensor(o)) {
            return py::cast(A.matmul(M->ndim() == 1 ? M->expand_dims(-1) : *M));
        }
        return not_implemented();
    };
    method(I, "__matmul__", interval_map);

    // Capsule and Ellipsoid: a vector or a set adds
    const auto capsule_sum = [](const Capsule &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A.plus(*v));
        }
        return not_implemented();
    };
    method(m.attr("Capsule"), "__add__", capsule_sum);
    method(m.attr("Capsule"), "__radd__", capsule_sum);
    const auto ellipsoid_sum = [](const Ellipsoid &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        // a vector (..., n) as it is, a number on every coordinate
        if (const auto v = aux_shift_of(o, A.dim(), "the vector")) {
            return py::cast(A.plus(*v));
        }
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
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (as_tensor(o)) {
            return object_of(A.plus(operand_set(o).get()));
        }
        return not_implemented();
    };
    method(F, "__add__", fullspace_sum);
    method(F, "__radd__", fullspace_sum);
    // PolyZonotope: a point or a number shifts it, a set adds, a matrix maps it, a number scales it
    const auto poly_zonotope_sum = [](const PolyZonotope &A, const py::object &o) -> py::object {
        if (py::isinstance<ContSet>(o)) {
            return object_of(plus(A, set_of(o)));
        }
        if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
            return py::cast(A.plus(*v));
        }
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
            if (!aux_shift_of(o, A.dim(), "the point")) {
                return not_implemented();
            }
            return object_of(A.uminus()).attr("__add__")(o);
        });
        // the classes with a shift of their own keep it
        if (!py::hasattr(cls, "__sub__")) {
            method(cls, "__sub__", [](const ContSet &A, const py::object &o) -> py::object {
                if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
                    return object_of(A.minus(*v));
                }
                return not_implemented();
            });
        }
    }
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
