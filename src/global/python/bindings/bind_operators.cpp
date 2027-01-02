// bind_operators - the Python binding of operators
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// Sets the Python operator `name` of a class to the function f.
template <class F>
void aux_method(const py::object &cls, const char *name, F f) {
    cls.attr(name) = py::cpp_function(f, py::is_method(cls));
}

/// Whether A holds tensors or matrices: a one-axis operand then loses its axis, as in NumPy.
template <class T>
bool aux_has_elements(const T &A) {
    if constexpr (requires { A.elem_rank(); }) {
        if (A.elem_rank() == 2) {
            return true;
        }
    }
    if constexpr (requires { A.tensor_elements(); }) {
        return A.tensor_elements();
    }
    return false;
}

/// The error of * with a matrix or a set: * scales by a number, @ maps.
[[noreturn]] void aux_star_refused(const char *name) {
    CORA_FAIL(Error::noops, std::string("* multiplies a ") + name +
                                " by a number only; use M @ S (or S @ M) for a linear map");
}

/// The product of a PolyZonotope with another set o: A @ o or A * o, the converted o on the left if
/// reflected; nothing for another o.
std::optional<py::object> aux_set_product(const PolyZonotope &A, const py::object &o, bool matmul,
                                          bool reflected) {
    if (!(py::isinstance<PolyZonotope>(o) || py::isinstance<Zonotope>(o) ||
          py::isinstance<Interval>(o))) {
        return std::nullopt;
    }
    const auto product = [matmul](const PolyZonotope &X, const ContSet &Y) {
        return py::cast(matmul ? X.matmul(Y) : X.times(Y));
    };
    if (!reflected) {
        return product(A, py::cast<const ContSet &>(o));
    }
    if (py::isinstance<Zonotope>(o)) {
        return product(PolyZonotope(py::cast<const Zonotope &>(o)), A);
    }
    if (py::isinstance<Interval>(o)) {
        return product(PolyZonotope(py::cast<const Interval &>(o)), A);
    }
    return product(py::cast<const PolyZonotope &>(o), A);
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
            return map(A, M->ndim() == 1 && !aux_has_elements(A) ? M->expand_dims(-2) : *M);
        }
        if constexpr (std::is_same_v<T, PolyZonotope>) {
            if (const std::optional<py::object> S = aux_set_product(A, o, true, true)) {
                return *S;
            }
        }
        return not_implemented();
    });
    set("__matmul__", [map](const T &A, const py::object &o) -> py::object {
        if (const std::optional<Tensor> M = as_tensor(o)) {
            // tensors: X M on their last axis
            if constexpr (requires { A.matmul_right(*M); }) {
                if (A.tensor_elements()) {
                    return py::cast(A.matmul_right(*M));
                }
            }
            return map(A, M->ndim() == 1 ? M->expand_dims(-2) : M->matrix_transpose());
        }
        if constexpr (std::is_same_v<T, PolyZonotope>) {
            if (const std::optional<py::object> S = aux_set_product(A, o, true, false)) {
                return *S;
            }
        }
        return not_implemented();
    });
    // a number from either side; an array or a set is a mistake for @
    const auto product = [scale, name](const T &A, const py::object &o,
                                       [[maybe_unused]] bool reflected) -> py::object {
        // a polynomial zonotope takes the product of the two sets
        if constexpr (std::is_same_v<T, Zonotope> || std::is_same_v<T, Interval>) {
            if (py::isinstance<PolyZonotope>(o)) {
                return not_implemented();
            }
        }
        if (is_number(o)) {
            return scale(A, py::cast<double>(o));
        }
        if constexpr (std::is_same_v<T, PolyZonotope>) {
            if (const std::optional<py::object> S = aux_set_product(A, o, false, reflected)) {
                return *S;
            }
        }
        if (as_tensor(o) || py::isinstance<ContSet>(o)) {
            aux_star_refused(name);
        }
        return not_implemented();
    };
    set("__mul__", [product](const T &A, const py::object &o) { return product(A, o, false); });
    set("__rmul__", [product](const T &A, const py::object &o) { return product(A, o, true); });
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

/// The `polytope_sum` of the operators.
py::object aux_polytope_sum(const Polytope &A, const py::object &o) {
    if (py::isinstance<Polytope>(o)) {
        return py::cast(A.plus(py::cast<Polytope>(o)));
    }
    if (py::isinstance<Interval>(o)) {
        return py::cast(A.plus(py::cast<Interval>(o)));
    }
    // a matrix polytope is shifted by a matrix or a number
    if (A.elem_rank() == 2) {
        if (is_number(o)) {
            const Tensor W = A.vertex_matrices();
            return py::cast(A.plus(W.full_like({1, 1}, py::cast<double>(o))));
        }
        const std::optional<Tensor> M = as_tensor(o);
        return M ? py::cast(A.plus(*M)) : not_implemented();
    }
    // a point (..., n) as it is, a number on every coordinate
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A.plus(*v));
    }
    return not_implemented();
}

/// The operator `__matmul__` of Polytope.
py::object aux_polytope_matmul(const Polytope &A, const py::object &o) {
    if (A.elem_rank() == 2 && py::isinstance<Polytope>(o)) {
        return py::cast(A.matmul(py::cast<Polytope>(o)));
    }
    // of a matrix polytope X @ M, of a polytope of vectors x @ M for every point x
    if (const std::optional<Tensor> M = as_tensor(o)) {
        if (A.elem_rank() == 2) {
            return py::cast(A.matmul_right(M->ndim() == 1 ? M->expand_dims(-1) : *M));
        }
        return py::cast(M->ndim() == 1 ? M->expand_dims(-2) * A : M->matrix_transpose() * A);
    }
    return not_implemented();
}

/// A polytope times a number: a matrix polytope scales its vertex matrices.
py::object aux_polytope_scaled(const Polytope &A, double s) {
    if (A.elem_rank() == 2) {
        return py::cast(Polytope::matrix(A.vertex_matrices() * s));
    }
    return aux_scaled<Polytope>(A, s);
}

/// The `polygon_sum` of the operators.
py::object aux_polygon_sum(const Polygon &A, const py::object &o) {
    if (py::isinstance<Polygon>(o)) {
        return py::cast(A.plus(py::cast<Polygon>(o)));
    }
    if (const auto v = aux_shift_of(o, 2, "the point")) {
        return py::cast(A.plus(*v));
    }
    return not_implemented();
}

/// The `con_zonotope_sum` of the operators.
py::object aux_con_zonotope_sum(const ConZonotope &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A + *v);
    }
    return not_implemented();
}

/// The `bundle_sum` of the operators.
py::object aux_bundle_sum(const ZonoBundle &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A.plus(*v));
    }
    return not_implemented();
}

/// The `zonotope_sum` of the operators.
py::object aux_zonotope_sum(const Zonotope &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A + *v);
    }
    return not_implemented();
}

/// The `array_of` of the operators.
std::optional<Tensor> aux_array_of(const py::object &o) {
    if (!as_tensor(o)) {
        return std::nullopt;
    }
    return point_of(o, "the operand");
}

/// The `interval_sum` of the operators.
py::object aux_interval_sum(const Interval &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (is_number(o)) {
        return py::cast(A + py::cast<double>(o));
    }
    if (const std::optional<Tensor> v = aux_array_of(o)) {
        return py::cast(A + *v);
    }
    return not_implemented();
}

/// The `interval_map` of the operators.
py::object aux_interval_map(const Interval &A, const py::object &o) {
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
        return py::cast(A.matmul(M->ndim() == 1 && !aux_has_elements(A) ? M->expand_dims(-1) : *M));
    }
    return not_implemented();
}

/// The `capsule_sum` of the operators.
py::object aux_capsule_sum(const Capsule &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A.plus(*v));
    }
    return not_implemented();
}

/// The `ellipsoid_sum` of the operators.
py::object aux_ellipsoid_sum(const Ellipsoid &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    // a vector (..., n) as it is, a number on every coordinate
    if (const auto v = aux_shift_of(o, A.dim(), "the vector")) {
        return py::cast(A.plus(*v));
    }
    return not_implemented();
}

/// The `fullspace_sum` of the operators.
py::object aux_fullspace_sum(const Fullspace &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (as_tensor(o)) {
        return object_of(A.plus(operand_set(o).get()));
    }
    return not_implemented();
}

/// The `poly_zonotope_sum` of the operators.
py::object aux_poly_zonotope_sum(const PolyZonotope &A, const py::object &o) {
    if (py::isinstance<ContSet>(o)) {
        return object_of(plus(A, set_of(o)));
    }
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A.plus(*v));
    }
    return not_implemented();
}

/// The operator `__sub__` of Polytope.
py::object aux_polytope_sub(const Polytope &A, const py::object &o) {
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A.minus(*v));
    }
    return not_implemented();
}

/// The operator `__sub__` of Polygon.
py::object aux_polygon_sub(const Polygon &A, const py::object &o) {
    if (const auto v = aux_shift_of(o, 2, "the point")) {
        return object_of(A.minus(*v));
    }
    return not_implemented();
}

/// The operator `__sub__` of ConZonotope.
py::object aux_con_zonotope_sub(const ConZonotope &A, const py::object &o) {
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A - *v);
    }
    return not_implemented();
}

/// The scale of the products of ConZonotope.
auto aux_con_zonotope_scale(const ConZonotope &A, double s) {
    return py::cast(with_shape_of(ConZonotope(A.c() * s, A.generators() * s, A.A(), A.b()), A));
}

/// The scale of the products of ZonoBundle.
auto aux_zono_bundle_scale(const ZonoBundle &A, double s) {
    return py::cast(A.linear_map(A.zonotopes().front().center().eye_like(A.dim()) * s));
}

/// The operator `__sub__` of Zonotope.
py::object aux_zonotope_sub(const Zonotope &A, const py::object &o) {
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return py::cast(A - *v);
    }
    return not_implemented();
}

/// The operator `__matmul__` of Zonotope.
py::object aux_zonotope_matmul(const Zonotope &A, const py::object &o) {
    if (py::isinstance<Zonotope>(o)) {
        return py::cast(A.matmul(py::cast<Zonotope>(o)));
    }
    // a 1-D array is the column vector of the product
    if (const std::optional<Tensor> M = as_tensor(o)) {
        return py::cast(
            A.matmul_right(M->ndim() == 1 && !aux_has_elements(A) ? M->expand_dims(-1) : *M));
    }
    return not_implemented();
}

/// The operator `__sub__` of Interval.
py::object aux_interval_sub(const Interval &A, const py::object &o) {
    if (py::isinstance<Interval>(o)) {
        return py::cast(A - py::cast<Interval>(o));
    }
    if (is_number(o)) {
        return py::cast(A + -py::cast<double>(o));
    }
    if (const std::optional<Tensor> v = aux_array_of(o)) {
        return py::cast(A - *v);
    }
    return not_implemented();
}

/// The operator `__rsub__` of Interval.
py::object aux_interval_rsub(const Interval &A, const py::object &o) {
    if (is_number(o)) {
        return py::cast(-A + py::cast<double>(o));
    }
    if (const std::optional<Tensor> v = aux_array_of(o)) {
        return py::cast(*v - A);
    }
    return not_implemented();
}

/// The operator `__truediv__` of Interval.
py::object aux_interval_truediv(const Interval &A, const py::object &o) {
    if (is_number(o)) {
        return py::cast(A / py::cast<double>(o));
    }
    return not_implemented();
}

/// The operator `__rtruediv__` of Interval.
py::object aux_interval_rtruediv(const Interval &A, const py::object &o) {
    if (is_number(o) || as_tensor(o)) {
        return py::cast(Interval::rdivide(operand(A, o, "the numerator"), A));
    }
    return not_implemented();
}

/// The operator `__pow__` of Interval.
py::object aux_interval_pow(const Interval &A, const py::object &o) {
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
}

/// The operator `__rpow__` of Interval.
py::object aux_interval_rpow(const Interval &A, const py::object &o) {
    if (is_number(o) || as_tensor(o)) {
        return py::cast(Interval::power(operand(A, o, "the base"), A));
    }
    return not_implemented();
}

/// The operator `__le__` of Interval.
py::object aux_interval_le(const Interval &A, const py::object &o) {
    if (py::isinstance<Interval>(o)) {
        return py::cast(A <= py::cast<Interval>(o));
    }
    return not_implemented();
}

/// The operator `__lt__` of Interval.
py::object aux_interval_lt(const Interval &A, const py::object &o) {
    if (py::isinstance<Interval>(o)) {
        return py::cast(A < py::cast<Interval>(o));
    }
    return not_implemented();
}

/// The scale of the products of Fullspace.
auto aux_fullspace_scale(const Fullspace &A, double s) {
    return object_of(A.linear_map(Tensor::from_data({s}, {1, 1})));
}

/// The operator `__rsub__` of ContSet.
py::object aux_cont_set_rsub(const ContSet &A, const py::object &o) {
    if (!aux_shift_of(o, A.dim(), "the point")) {
        return not_implemented();
    }
    return object_of(A.uminus()).attr("__add__")(o);
}

/// The operator `__sub__` of ContSet.
py::object aux_cont_set_sub(const ContSet &A, const py::object &o) {
    if (const auto v = aux_shift_of(o, A.dim(), "the point")) {
        return object_of(A.minus(*v));
    }
    return not_implemented();
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_operators(py::module_ &m) {
    // Numpy ---------------------------------------------------------------------------------------

    const py::object Z = m.attr("Zonotope"), I = m.attr("Interval"), E = m.attr("EmptySet"),
                     F = m.attr("Fullspace");
    const py::object CZ = m.attr("ConZonotope");
    CZ.attr("__array_ufunc__") = py::none();
    m.attr("Polytope").attr("__array_ufunc__") = py::none();
    m.attr("Ellipsoid").attr("__array_ufunc__") = py::none();
    m.attr("Capsule").attr("__array_ufunc__") = py::none();
    Z.attr("__array_ufunc__") = py::none();
    I.attr("__array_ufunc__") = py::none();
    E.attr("__array_ufunc__") = py::none();
    F.attr("__array_ufunc__") = py::none();


    // Polytope ------------------------------------------------------------------------------------

    const py::object P = m.attr("Polytope");
    aux_method(P, "__add__", &aux_polytope_sum);
    aux_method(P, "__radd__", &aux_polytope_sum);
    aux_method(P, "__sub__", aux_polytope_sub);
    bind_products<Polytope>(
        P, "Polytope", [](const Polytope &A, const Tensor &M) { return py::cast(M * A); },
        aux_polytope_scaled);
    aux_method(P, "__matmul__", &aux_polytope_matmul);


    // Polygon -------------------------------------------------------------------------------------

    const py::object PG = m.attr("Polygon");
    PG.attr("__array_ufunc__") = py::none();
    aux_method(PG, "__add__", &aux_polygon_sum);
    aux_method(PG, "__radd__", &aux_polygon_sum);
    aux_method(PG, "__sub__", aux_polygon_sub);
    bind_products<Polygon>(
        PG, "Polygon", [](const Polygon &A, const Tensor &M) { return object_of(A.linear_map(M)); },
        aux_scaled<Polygon>);


    // ConZonotope ---------------------------------------------------------------------------------

    aux_method(CZ, "__add__", &aux_con_zonotope_sum);
    aux_method(CZ, "__radd__", &aux_con_zonotope_sum);
    aux_method(CZ, "__sub__", aux_con_zonotope_sub);
    bind_products<ConZonotope>(
        CZ, "ConZonotope", [](const ConZonotope &A, const Tensor &M) { return py::cast(M * A); },
        aux_con_zonotope_scale);


    // ZonoBundle ----------------------------------------------------------------------------------

    const py::object ZB = m.attr("ZonoBundle");
    ZB.attr("__array_ufunc__") = py::none();
    aux_method(ZB, "__add__", &aux_bundle_sum);
    aux_method(ZB, "__radd__", &aux_bundle_sum);
    bind_products<ZonoBundle>(
        ZB, "ZonoBundle",
        [](const ZonoBundle &A, const Tensor &M) { return py::cast(A.linear_map(M)); },
        aux_zono_bundle_scale);


    // Zonotope ------------------------------------------------------------------------------------

    aux_method(Z, "__add__", &aux_zonotope_sum);
    aux_method(Z, "__radd__", &aux_zonotope_sum);
    aux_method(Z, "__sub__", aux_zonotope_sub);
    aux_method(Z, "__neg__", [](const Zonotope &A) { return -A; });
    bind_products<Zonotope>(
        Z, "Zonotope", [](const Zonotope &A, const Tensor &M) { return py::cast(M * A); },
        [](const Zonotope &A, double s) { return py::cast(s * A); });
    aux_method(Z, "__matmul__", aux_zonotope_matmul);
    aux_method(Z, "__pow__",
               [](const Zonotope &A, int64_t k) { return mat_exp::matrix_power(A, k); });


    // Interval ------------------------------------------------------------------------------------

    aux_method(I, "__add__", &aux_interval_sum);
    aux_method(I, "__radd__", &aux_interval_sum);
    aux_method(I, "__sub__", aux_interval_sub);
    aux_method(I, "__rsub__", aux_interval_rsub);
    aux_method(I, "__truediv__", aux_interval_truediv);
    aux_method(I, "__rtruediv__", aux_interval_rtruediv);
    aux_method(I, "__pow__", aux_interval_pow);
    aux_method(I, "__rpow__", aux_interval_rpow);
    aux_method(I, "__le__", aux_interval_le);
    aux_method(I, "__lt__", aux_interval_lt);
    aux_method(I, "__neg__", [](const Interval &A) { return -A; });
    aux_method(I, "__pos__", [](const Interval &A) { return +A; });
    bind_products<Interval>(
        I, "Interval", [](const Interval &A, const Tensor &M) { return py::cast(M * A); },
        [](const Interval &A, double s) { return py::cast(s * A); });
    aux_method(I, "__matmul__", &aux_interval_map);


    // Capsule -------------------------------------------------------------------------------------

    aux_method(m.attr("Capsule"), "__add__", &aux_capsule_sum);
    aux_method(m.attr("Capsule"), "__radd__", &aux_capsule_sum);


    // Ellipsoid -----------------------------------------------------------------------------------

    aux_method(m.attr("Ellipsoid"), "__add__", &aux_ellipsoid_sum);
    aux_method(m.attr("Ellipsoid"), "__radd__", &aux_ellipsoid_sum);
    bind_products<Ellipsoid>(
        m.attr("Ellipsoid"), "Ellipsoid",
        [](const Ellipsoid &A, const Tensor &M) { return py::cast(A.linear_map(M)); },
        aux_scaled<Ellipsoid>);
    bind_products<Capsule>(
        m.attr("Capsule"), "Capsule",
        [](const Capsule &A, const Tensor &M) { return py::cast(M * A); }, aux_scaled<Capsule>);
    bind_products<EmptySet>(
        E, "EmptySet", [](const EmptySet &A, const Tensor &M) { return py::cast(M * A); },
        [](const EmptySet &A, double s) { return py::cast(s * A); });


    // Fullspace -----------------------------------------------------------------------------------

    aux_method(F, "__add__", &aux_fullspace_sum);
    aux_method(F, "__radd__", &aux_fullspace_sum);


    // PolyZonotope --------------------------------------------------------------------------------

    aux_method(m.attr("PolyZonotope"), "__add__", &aux_poly_zonotope_sum);
    aux_method(m.attr("PolyZonotope"), "__radd__", &aux_poly_zonotope_sum);
    bind_products<PolyZonotope>(
        m.attr("PolyZonotope"), "PolyZonotope",
        [](const PolyZonotope &A, const Tensor &M) { return py::cast(A.linear_map(M)); },
        aux_scaled<PolyZonotope>);
    bind_products<Fullspace>(
        F, "Fullspace", [](const Fullspace &A, const Tensor &M) { return object_of(M * A); },
        aux_fullspace_scale);


    // Shifts --------------------------------------------------------------------------------------

    for (const char *name : {"Zonotope", "Polytope", "ConZonotope", "ZonoBundle", "Capsule",
                             "Ellipsoid", "PolyZonotope"}) {
        const py::object cls = m.attr(name);
        aux_method(cls, "__rsub__", aux_cont_set_rsub);
        if (!py::hasattr(cls, "__sub__")) {
            aux_method(cls, "__sub__", aux_cont_set_sub);
        }
    }
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
