// convert - what crosses between Python and C++: arrays, sets, option structs, errors
//
// Arrays: a torch tensor runs on the libtorch backend (when the package is built against torch,
// CORACPP_PYTHON_TORCH), a numpy array on Eigen over the array's own memory, and results come
// back as numpy arrays over the tensor's memory: no copy either way. A vector is 1-D in Python
// and in C++ (#163); matrix_of reads a matrix. Sets: any
// cora set, a Python subclass of ContSet included, becomes a cora::sets::Set and comes back as the
// object of its class. Option structs: a problem and an algorithm are filled from keyword
// arguments through their field lists; a keyword that fits none is refused with the closest name.
// Only conversion lives here, no computation.
//
// Syntax:
//           Tensor t = tensor_of(obj);
//           py::object o = values(t);
//           Set S = set_of(obj);
//           ReachProblem p = fill<ReachProblem>(kwargs);
//           auto alg = algorithm<alg::LinearReach>("standard", kwargs);
//
// See also: bindings.cpp, cora/global/options.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/global/backend/host.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/python_backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): the bindings convert to torch tensors
#include "cora/global/backend/torch.h"
#include <torch/extension.h>
#endif

namespace cora::python {

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

namespace py = pybind11;


// Arrays ------------------------------------------------------------------------------------------

/// A numpy array or torch tensor in a signature: the stubs (scripts/stubs.py) show it as `Array`.
class Array : public py::object {
  public:
    PYBIND11_OBJECT_CVT(Array, py::object, any_object, share_object)
    Array() = default;
    static bool any_object(PyObject *) { return true; }
    static PyObject *share_object(PyObject *o) { return py::handle(o).inc_ref().ptr(); }
};

} // namespace cora::python

/// The name pybind11 prints for an Array in a signature.
namespace pybind11::detail {
template <>
struct handle_type_name<cora::python::Array> {
    static constexpr auto name = const_name("Array");
};
} // namespace pybind11::detail

namespace cora::python {

/// Whether the GIL can still be taken: not once the interpreter is finalized (at process exit,
/// when static objects holding Python objects are destroyed).
inline bool python_alive() { return Py_IsInitialized() != 0; }

/// What keeps a Python object alive while a tensor borrows its memory; released under the GIL.
inline std::shared_ptr<const void> keep_alive(const py::handle &o) {
    PyObject *p = o.ptr();
    Py_INCREF(p);
    return std::shared_ptr<const void>(p, [](const void *q) {
        if (!python_alive()) {
            return; // the interpreter is gone: leak, as Python does at exit
        }
        py::gil_scoped_acquire gil;
        Py_DECREF(static_cast<PyObject *>(const_cast<void *>(q)));
    });
}

/// Refuses complex numbers: numpy would drop the imaginary part with a mere warning.
inline void refuse_complex(const py::handle &o) {
    if (py::isinstance<py::array>(o) && py::cast<py::array>(o).dtype().kind() == 'c') {
        CORA_FAIL(Error::wrong_value, "complex numbers are not supported: give the real part, or "
                                      "the real and the imaginary part as two rows");
    }
}

/// A numpy array (or a list) as a host tensor over the array's memory, without a copy; a copy
/// only for an array that is not C-contiguous or not float64/float32. `column` makes a 1-D array
/// a column.
inline Tensor host_tensor(const py::handle &o, bool column) {
    const uint8_t id = backend().id() == backend_id::lean ? backend_id::lean : backend_id::eigen;
    refuse_complex(o);
    py::array a = py::array::ensure(o);
    if (!a) {
        CORA_FAIL(Error::wrong_value, "expected a numpy array");
    }
    const bool f32 = a.dtype().is(py::dtype::of<float>()) && id == backend_id::eigen;
    const bool usable = f32 || a.dtype().is(py::dtype::of<double>());
    if (!usable || !(a.flags() & py::array::c_style)) {
        a = py::array_t < double, py::array::c_style | py::array::forcecast > ::ensure(o);
    }
    Shape shape(std::vector<int64_t>(a.shape(), a.shape() + a.ndim()));
    if (column && a.ndim() == 1) {
        shape.push_back(1);
    }
    return host_borrow(a.data(), f32 ? DType::float32 : DType::float64, shape, keep_alive(a), id);
}

/// A host tensor as a numpy array of `shape` over the tensor's memory, without a copy: a capsule
/// keeps the tensor alive. Read-only unless the array is the memory's only holder.
inline py::array host_array(const Tensor &t, const Shape &shape) {
    const HostView v = host_view(t);
    const bool f32 = v.dtype == DType::float32;
    const py::ssize_t item = f32 ? sizeof(float) : sizeof(double);
    std::vector<py::ssize_t> dims(shape.begin(), shape.end()), strides(dims.size());
    py::ssize_t step = item;
    for (std::size_t d = dims.size(); d-- > 0;) {
        strides[d] = step;
        step *= dims[d];
    }
    py::capsule base(new Tensor::Ptr(t.ptr()),
                     [](void *p) { delete static_cast<Tensor::Ptr *>(p); });
    py::array out(f32 ? py::dtype::of<float>() : py::dtype::of<double>(), dims, strides, v.data,
                  base);
    if (!v.unique) {
        out.attr("setflags")(py::arg("write") = false);
    }
    return out;
}

/// A matrix (or a batch) in the array type of its backend.
inline Array matrix(const Tensor &t) {
    if (python_backends_registered()) {
        if (auto a = python_array_of(t)) {
            return Array(*a);
        }
    }
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): the bindings convert to torch tensors
    if (is_torch(t)) {
        return py::cast(to_torch(t));
    }
#endif
    if (is_host(t)) {
        return host_array(t, t.shape());
    }
    CORA_FAIL(Error::not_supported, std::string("a tensor of the backend '") + t.backend_name() +
                                        "' has no array type in Python; use the eigen, torch or "
                                        "lean backend");
}

/// A torch tensor or numpy array (or a list of numbers) as a Tensor on its backend, of its own
/// shape: a 1-D array is a vector (n), as point_of reads it (#163); nothing for anything else.
inline std::optional<Tensor> as_tensor(const py::handle &o) {
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): the bindings convert to torch tensors
    py::detail::make_caster<torch::Tensor> torch_caster;
    if (torch_caster.load(o, /*convert=*/false)) {
        return from_torch(py::cast<torch::Tensor>(o));
    }
#endif
    // an array of a backend written in Python
    if (python_backends_registered()) {
        if (std::optional<Tensor> t = python_array_tensor(o)) {
            return t;
        }
    }
    if (py::isinstance<py::array>(o) || py::isinstance<py::list>(o) ||
        py::isinstance<py::tuple>(o)) {
        refuse_complex(o);
        const py::array a = py::array_t<double, py::array::forcecast>::ensure(o);
        if (!a || a.ndim() == 0) {
            return std::nullopt;
        }
        return host_tensor(o, false);
    }
    return std::nullopt;
}

/// A point (..., n) from Python as it is: a torch tensor, a numpy array or list (1-D, or a batch
/// (..., n)), or a number (a point of one coordinate). The layout of a set's points (#163).
inline Tensor point_of(const py::handle &o, const char *what) {
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): the bindings convert to torch tensors
    py::detail::make_caster<torch::Tensor> torch_caster;
    if (torch_caster.load(o, /*convert=*/false)) {
        return from_torch(py::cast<torch::Tensor>(o));
    }
#endif
    // an array of a backend written in Python
    if (python_backends_registered()) {
        if (std::optional<Tensor> t = python_array_tensor(o)) {
            return *t;
        }
    }
    if (py::isinstance<py::array>(o) || py::isinstance<py::list>(o) ||
        py::isinstance<py::tuple>(o) || py::isinstance<py::float_>(o) ||
        py::isinstance<py::int_>(o)) {
        refuse_complex(o);
        py::array a = py::array_t<double, py::array::forcecast>::ensure(o);
        if (a && a.ndim() >= 1) {
            return host_tensor(o, false);
        }
        if (a && a.ndim() == 0) {
            return host_tensor(a.reshape({1}), false);
        }
    }
    CORA_FAIL(Error::wrong_value,
              std::string(what) +
                  " must be a point: a torch tensor (..., n), a numpy array or a number");
}

/// A mask in the array type of its backend: a bool for one set, a bool array of the batch shape
/// for a batch (#163).
inline py::object values(const sets::Mask &m) {
    if (m.tensor().ndim() == 0) {
        return py::bool_(m.all());
    }
    const Array a = matrix(m.tensor());
    // numpy and torch name the cast differently
    return py::hasattr(a, "astype") ? py::object(a.attr("astype")("bool"))
                                    : py::object(a.attr("bool")());
}

/// A tensor in the array type of its backend, of its own shape; a 0-d result is a float.
inline py::object values(const Tensor &t) {
#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): the bindings convert to torch tensors
    if (is_torch(t)) {
        return py::cast(to_torch(t));
    }
#endif
    if (t.ndim() == 0) {
        return py::cast(t.item());
    }
    if (python_backends_registered()) {
        if (auto a = python_array_of(t)) {
            return *a;
        }
    }
    if (is_host(t)) {
        return host_array(t, t.shape());
    }
    CORA_FAIL(Error::not_supported, std::string("a tensor of the backend '") + t.backend_name() +
                                        "' has no array type in Python; use the eigen, torch or "
                                        "lean backend");
}

/// As as_tensor, an Error if it is not an array.
inline Tensor tensor_of(const py::handle &o, const char *what) {
    if (std::optional<Tensor> t = as_tensor(o)) {
        return *t;
    }
    CORA_FAIL(Error::wrong_value, std::string(what) + " must be a numpy array or a torch tensor");
}

/// The numbers that define an object of the user, without NaN: found later, a NaN shows as a
/// failed step or an unbounded set. Read while the inputs are checked, up to 10000 numbers: a
/// larger array enters without a copy, and reading it would cost more than the call.
inline Tensor given(Tensor t, const char *what) {
    if (checks_enabled() && t.numel() > 0 && t.numel() <= 10000 && t.isnan().max().item() > 0) {
        CORA_FAIL(Error::wrong_value, std::string(what) + " holds NaN");
    }
    return t;
}

/// The numbers of an array row by row, none for None.
inline std::vector<double> numbers_of(const py::object &o, const char *what) {
    return o.is_none() ? std::vector<double>() : point_of(o, what).data();
}

/// The rows of a matrix with n columns as an array (m, n).
inline py::array_t<double> matrix_array(const std::vector<double> &A, int n) {
    const py::ssize_t rows = n > 0 ? py::ssize_t(A.size()) / n : 0;
    return py::array_t<double>({rows, py::ssize_t(n)}, A.data());
}

/// A matrix (rows, cols) from Python as it is: a torch tensor, a numpy array or a list of rows.
/// A vector is no matrix (it is one point, as point_of reads it), so it is refused.
inline Tensor matrix_of(const py::handle &o, const char *what) {
    const Tensor t = point_of(o, what);
    if (t.ndim() < 2) {
        CORA_FAIL(Error::wrong_value,
                  std::string(what) + " must be a matrix (rows, cols), not a vector");
    }
    return t;
}


// Sets --------------------------------------------------------------------------------------------

/// Any cora set as a Set: a copy of a library set, the object itself for a Python subclass.
inline sets::Set set_of(const py::handle &o) {
    if (py::isinstance<sets::Zonotope>(o)) {
        return sets::Set(py::cast<sets::Zonotope>(o));
    }
    if (py::isinstance<sets::ConZonotope>(o)) {
        return sets::Set(py::cast<sets::ConZonotope>(o));
    }
    if (py::isinstance<sets::ZonoBundle>(o)) {
        return sets::Set(py::cast<sets::ZonoBundle>(o));
    }
    if (py::isinstance<sets::Polytope>(o)) {
        return sets::Set(py::cast<sets::Polytope>(o));
    }
    if (py::isinstance<sets::Polygon>(o)) {
        return sets::Set(py::cast<sets::Polygon>(o));
    }
    if (py::isinstance<sets::Ellipsoid>(o)) {
        return sets::Set(py::cast<sets::Ellipsoid>(o));
    }
    if (py::isinstance<sets::Capsule>(o)) {
        return sets::Set(py::cast<sets::Capsule>(o));
    }
    if (py::isinstance<sets::PolyZonotope>(o)) {
        return sets::Set(py::cast<sets::PolyZonotope>(o));
    }
    if (py::isinstance<sets::ConPolyZono>(o)) {
        return sets::Set(py::cast<sets::ConPolyZono>(o));
    }
    // the remaining set classes
    if (py::isinstance<sets::LevelSet>(o)) {
        return sets::Set(py::cast<sets::LevelSet>(o));
    }
    if (py::isinstance<sets::Interval>(o)) {
        return sets::Set(py::cast<sets::Interval>(o));
    }
    if (py::isinstance<sets::EmptySet>(o)) {
        return sets::Set(py::cast<sets::EmptySet>(o));
    }
    if (py::isinstance<sets::Fullspace>(o)) {
        return sets::Set(py::cast<sets::Fullspace>(o));
    }
    if (py::isinstance<sets::ContSet>(o)) {
        // the Python object owns the C++ part; the Set keeps the object alive
        const sets::ContSet *S = py::cast<const sets::ContSet *>(o);
        py::object keep = py::reinterpret_borrow<py::object>(o);
        auto release = [keep](const sets::ContSet *) mutable {
            if (!python_alive()) {
                keep.release(); // the interpreter is gone: leak, as Python does at exit
                return;
            }
            py::gil_scoped_acquire gil;
            keep = py::object();
        };
        return sets::Set(std::shared_ptr<const sets::ContSet>(S, release));
    }
    // anything else is not a set
    CORA_FAIL(Error::wrong_value,
              "expected a set (Zonotope, ConZonotope, ZonoBundle, Polytope, Polygon, Ellipsoid, "
              "Capsule, PolyZonotope, ConPolyZono, LevelSet, "
              "Interval, EmptySet, Fullspace, a ContSet), got " +
                  std::string(py::str(py::type::of(o).attr("__name__"))));
}

/// A Set as the Python object of its class.
inline py::object object_of(const sets::Set &S) {
    switch (S.class_id()) {
    case sets::ClassId::zonotope:
        return py::cast(S.as<sets::Zonotope>());
    case sets::ClassId::con_zonotope:
        return py::cast(S.as<sets::ConZonotope>());
    case sets::ClassId::zono_bundle:
        return py::cast(S.as<sets::ZonoBundle>());
    case sets::ClassId::polytope:
        return py::cast(S.as<sets::Polytope>());
    // the vertex sets, the ellipsoids and the polynomial sets
    case sets::ClassId::polygon:
        return py::cast(S.as<sets::Polygon>());
    case sets::ClassId::ellipsoid:
        return py::cast(S.as<sets::Ellipsoid>());
    case sets::ClassId::capsule:
        return py::cast(S.as<sets::Capsule>());
    case sets::ClassId::poly_zonotope:
        return py::cast(S.as<sets::PolyZonotope>());
    case sets::ClassId::con_poly_zono:
        return py::cast(S.as<sets::ConPolyZono>());
    case sets::ClassId::level_set:
        return py::cast(S.as<sets::LevelSet>());
    // the interval and the sets that are not sums of generators
    case sets::ClassId::interval:
        return py::cast(S.as<sets::Interval>());
    case sets::ClassId::empty_set:
        return py::cast(S.as<sets::EmptySet>());
    case sets::ClassId::fullspace:
        return py::cast(S.as<sets::Fullspace>());
    // other sets stay Python references
    default:
        return py::cast(&S.get(), py::return_value_policy::reference);
    }
}


// Option structs ----------------------------------------------------------------------------------

/// A value of a field from Python; the tensors of the problems are points: vectors (n) or rows.
template <class T>
T value_of(const py::handle &o, const char *name) {
    if constexpr (std::is_same_v<T, Tensor>) {
        return point_of(o, name);
    } else if constexpr (std::is_same_v<T, std::optional<Tensor>>) {
        if (o.is_none()) {
            return std::nullopt;
        }
        return point_of(o, name);
    } else if constexpr (std::is_same_v<T, std::optional<sets::Set>>) {
        if (o.is_none()) {
            return std::nullopt;
        }
        return set_of(o);
    } else if constexpr (std::is_same_v<T, dynamics::alg::LinearStep>) {
        // "cora", "closed_form" or "coralean"
        const std::string text = py::cast<std::string>(o);
        if (text == "cora") {
            return dynamics::alg::LinearStep::cora;
        }
        if (text == "closed_form") {
            return dynamics::alg::LinearStep::closed_form;
        }
        if (text == "coralean") {
            return dynamics::alg::LinearStep::coralean;
        }
        CORA_FAIL(Error::wrong_value, std::string(name) +
                                          " must be 'cora', 'closed_form' or 'coralean', got '" +
                                          text + "'");
    } else if constexpr (std::is_same_v<T, dynamics::alg::Curvature>) {
        // "auto", "matrix" or "speed"
        const std::string text = py::cast<std::string>(o);
        if (text == "auto") {
            return dynamics::alg::Curvature::automatic;
        }
        if (text == "matrix") {
            return dynamics::alg::Curvature::matrix;
        }
        if (text == "speed") {
            return dynamics::alg::Curvature::speed;
        }
        CORA_FAIL(Error::wrong_value,
                  std::string(name) + " must be 'auto', 'matrix' or 'speed', got '" + text + "'");
    } else if constexpr (std::is_same_v<T, dynamics::alg::ErrorBound>) {
        // "region" or "loop"
        const std::string text = py::cast<std::string>(o);
        if (text == "region") {
            return dynamics::alg::ErrorBound::region;
        }
        if (text == "loop") {
            return dynamics::alg::ErrorBound::loop;
        }
        CORA_FAIL(Error::wrong_value,
                  std::string(name) + " must be 'region' or 'loop', got '" + text + "'");
    } else {
        return py::cast<T>(o);
    }
}

/// S with the fields given in kwargs; the keys used are removed from kwargs.
template <class S>
S fill(S s, py::dict &kwargs) {
    std::apply(
        [&](const auto &...f) {
            (([&] {
                 if (!kwargs.contains(f.name)) {
                     return;
                 }
                 using T = std::decay_t<decltype(s.*(f.member))>;
                 s.*(f.member) = value_of<T>(kwargs[f.name], f.name);
                 PyDict_DelItemString(kwargs.ptr(), f.name);
             }()),
             ...);
        },
        S::fields());
    return s;
}

/// The names of the alternatives of an algorithm variant.
template <class Variant, std::size_t... I>
std::vector<std::string> algorithm_names(std::index_sequence<I...>) {
    return {std::variant_alternative_t<I, Variant>::name...};
}
template <class Variant>
std::vector<std::string> algorithm_names() {
    return algorithm_names<Variant>(std::make_index_sequence<std::variant_size_v<Variant>>());
}

/// The fields of every alternative of an algorithm variant.
template <class Variant, std::size_t... I>
std::vector<std::string> algorithm_fields(std::index_sequence<I...>) {
    std::vector<std::string> out;
    (([&] {
         for (const std::string &f : field_names<std::variant_alternative_t<I, Variant>>()) {
             out.push_back(f);
         }
     }()),
     ...);
    return out;
}

/// The alternative of the variant named `name`, filled from kwargs; nothing if none has the name.
template <class Variant, std::size_t I = 0>
std::optional<Variant> algorithm(const std::string &name, py::dict &kwargs) {
    if constexpr (I == std::variant_size_v<Variant>) {
        return std::nullopt;
    } else {
        using A = std::variant_alternative_t<I, Variant>;
        if (name == A::name) {
            return Variant(fill(A{}, kwargs));
        }
        return algorithm<Variant, I + 1>(name, kwargs);
    }
}

/// An Error for keywords that no field took: an option of another algorithm is named so, any
/// other keyword gets the closest known name.
inline void refuse_leftovers(const py::dict &kwargs, const std::vector<std::string> &known,
                             const std::vector<std::string> &others = {},
                             const std::string &alg = "") {
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        if (std::find(others.begin(), others.end(), key) != others.end()) {
            CORA_FAIL(Error::redundant_name_value_pair,
                      "'" + key + "' is not an option of the algorithm '" + alg + "'");
        }
        CORA_FAIL(Error::redundant_name_value_pair,
                  "unknown keyword '" + key + "'" + did_you_mean(key, known));
    }
}

/// The message of an unknown algorithm name.
inline std::string unknown_algorithm(const std::string &name,
                                     const std::vector<std::string> &known) {
    std::string list;
    for (const std::string &k : known) {
        list += (list.empty() ? "'" : ", '") + k + "'";
    }
    const std::string hint = did_you_mean(name, known);
    return "unknown alg '" + name + "'" + hint + (hint.empty() ? "; use " : " Use ") + list;
}

/// The position of `value` among the `choices` of an option given as a string; Error::wrong_value
/// with the closest name for anything else, so that a misspelled name does not pick a default.
inline std::size_t choice_of(const std::string &option, const std::string &value,
                             const std::vector<std::string> &choices) {
    const auto found = std::find(choices.begin(), choices.end(), value);
    if (found != choices.end()) {
        return static_cast<std::size_t>(found - choices.begin());
    }
    std::string list;
    for (const std::string &c : choices) {
        list += (list.empty() ? "'" : ", '") + c + "'";
    }
    const std::string hint = did_you_mean(value, choices);
    CORA_FAIL(Error::wrong_value, "'" + value + "' is not an option of " + option + hint +
                                      (hint.empty() ? "; use " : " Use ") + list);
}

// NOLINTEND(backend,clones)

} // namespace cora::python

// ---------------------------------------  END OF CODE  ---------------------------------------- //
