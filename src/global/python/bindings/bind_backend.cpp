// bind_backend - the Python binding of backends written in Python
//
// cora.register_backend (cora/_python_backend.py) hands a class to _register_backend. The class
// implements the core of Tensor with the arrays of one library (docs/backend.md): add, matmul, ...,
// named after the Python array API standard. Here the class becomes a C++ backend through the
// factory form of register_backend: a PythonBackend holds the instance, a PyTensor holds one array.
// Every call into Python takes the GIL, also from a thread of the library that does not hold it; a
// Python exception becomes a cora::Error with the message of the exception (and a cora error keeps
// its identifier); what comes back is checked for its shape, dtype and device; objects are freed
// under the GIL, or left alone once the interpreter has ended. convert.h reads and writes the
// arrays of such a backend through python_array_tensor and python_array_of. A class registered as
// "torch" (torch's tensors, cora/_torch_backend.py) takes torch's reserved id where the package has
// no compiled torch.
//
// See also: bindings/bindings.h, python_backend.h, cora/_python_backend.py

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       08-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"
#include "global/python/python_backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <ranges>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): the arrays of a backend written in Python are converted to Tensor

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Binary = Tensor::Binary;
using Unary = Tensor::Unary;
using Reduce = Tensor::Reduce;

/// A Python object that is freed under the GIL, and left alone once the interpreter has ended.
class Owned {
  public:
    /// Holds the object; the GIL is held.
    explicit Owned(py::object object) : object_(std::move(object)) {}

    /// An owned object cannot be copied.
    Owned(const Owned &) = delete;

    /// An owned object cannot be assigned.
    Owned &operator=(const Owned &) = delete;

    /// Frees the object under the GIL, or leaks it when Python is gone (at process exit).
    ~Owned() {
        if (!python_alive()) {
            object_.release();
            return;
        }
        const py::gil_scoped_acquire gil;
        object_ = py::object();
    }

    /// The object.
    const py::object &get() const { return object_; }

  private:
    py::object object_;
};

/// The methods of the Python class, in the order of the enumerations of Tensor.
constexpr std::array<const char *, 15> kBinary = {
    "add",       "subtract", "multiply",   "divide",  "pow",
    "maximum",   "minimum",  "remainder",  "atan2",   "equal",
    "not_equal", "less",     "less_equal", "greater", "greater_equal"};
constexpr std::array<const char *, 24> kUnary = {
    "negative", "abs",  "sign",  "floor", "ceil",  "round", "sqrt",  "exp",
    "log",      "sin",  "cos",   "tan",   "asin",  "acos",  "atan",  "sinh",
    "cosh",     "tanh", "asinh", "acosh", "atanh", "isnan", "isinf", "isfinite"};
constexpr std::array<const char *, 6> kReduce = {"sum", "prod", "max", "min", "argmax", "argmin"};

/// "(2, 3)": the text of a shape.
std::string aux_text(const Shape &shape) {
    std::string out = "(";
    for (int64_t i = 0; i < shape.size(); ++i) {
        out += (i ? ", " : "") + std::to_string(shape[i]);
    }
    return out + (shape.size() == 1 ? ",)" : ")");
}

/// The shape as a Python tuple.
py::tuple aux_tuple(const Shape &shape) {
    py::tuple out(static_cast<std::size_t>(shape.size()));
    for (int64_t i = 0; i < shape.size(); ++i) {
        out[static_cast<std::size_t>(i)] = shape[i];
    }
    return out;
}

/// The shape of a Python tuple of ints.
Shape aux_shape(const py::handle &tuple) {
    std::vector<int64_t> sizes;
    for (const py::handle &d : tuple) {
        sizes.push_back(py::cast<int64_t>(d));
    }
    return Shape(sizes);
}

/// The shape of a broadcast, none where the shapes do not fit (Python then raises its own error).
std::optional<Shape> aux_broadcast(const Shape &a, const Shape &b) {
    const int64_t rank = std::max(a.size(), b.size());
    std::vector<int64_t> out(static_cast<std::size_t>(rank));
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t x = i < a.size() ? a[a.size() - 1 - i] : 1;
        const int64_t y = i < b.size() ? b[b.size() - 1 - i] : 1;
        if (x != y && x != 1 && y != 1) {
            return std::nullopt;
        }
        out[static_cast<std::size_t>(rank - 1 - i)] = x == 1 ? y : x;
    }
    return Shape(out);
}

/// Raises the Error of a Python exception: its message, with the class of the exception; a cora
/// error keeps its identifier, the built-in ones become the closest identifier.
[[noreturn]] void aux_raise(py::error_already_set &e, const std::string &where) {
    Error::Id id = Error::special_error;
    if (e.matches(PyExc_NotImplementedError)) {
        id = Error::not_supported;
    } else if (e.matches(PyExc_MemoryError)) {
        id = Error::out_of_memory;
    } else if (e.matches(PyExc_ValueError) || e.matches(PyExc_TypeError)) {
        id = Error::wrong_value;
    }
    const py::object &value = e.value();
    if (py::hasattr(value, "identifier")) {
        const std::string identifier = py::cast<std::string>(value.attr("identifier"));
        for (int i = 0; i < Error::count; ++i) {
            if (identifier == Error::identifier(static_cast<Error::Id>(i))) {
                id = static_cast<Error::Id>(i);
            }
        }
    }
    const std::string type = py::cast<std::string>(e.type().attr("__name__"));
    CORA_FAIL(id, where + " raised " + type + ": " + std::string(py::str(value)));
}

class PyTensor;

/// A backend written in Python: the instance of the registered class.
class PythonBackend final : public Tensor::Backend {
  public:
    /// The backend of one instance of the class; the GIL is held.
    explicit PythonBackend(py::object self)
        : self_(std::make_shared<Owned>(std::move(self))),
          device_(py::cast<std::string>(self_->get().attr("default_device"))) {}

    std::string default_device() const override { return device_; }

    // the GIL serializes the calls, and a thread that holds it while it waits for one would hang
    bool allows_threads() const override { return false; }

    Tensor::Ptr make(const std::vector<double> &data, const Shape &shape, const std::string &device,
                     DType dtype) const override;

    /// Calls the method of the instance with the arguments, under the GIL; a Python exception
    /// becomes a cora::Error.
    template <class... A>
    py::object call(const char *method, A &&...args) const {
        const py::gil_scoped_acquire gil;
        try {
            return self_->get().attr(method)(std::forward<A>(args)...);
        } catch (py::error_already_set &e) {
            aux_raise(e, std::string("the method ") + method + " of the backend '" + name() + "'");
        }
    }

    /// The tensor of an array that an operation returned, checked against what was expected: the
    /// dtype, the device and, if given, the shape.
    Tensor::Ptr wrap(py::object value, const std::optional<Shape> &shape, DType dtype,
                     const Device &device, const char *what) const;

    /// The tensor of an array of the library, as it is (an integer array becomes float64).
    Tensor::Ptr adopt(const py::handle &array) const;

    /// The instance.
    const py::object &self() const { return self_->get(); }

  private:
    std::shared_ptr<Owned> self_;
    std::string device_;
};

/// One array of a Python backend.
class PyTensor final : public Tensor::Impl {
  public:
    /// The tensor of an array with its shape, dtype and device.
    PyTensor(py::object array, const PythonBackend &owner, const Shape &extent, DType type,
             Device place)
        : Impl(extent, type, place, owner.id()), value_(std::move(array)), backend_(&owner) {}

    /// The array.
    const py::object &array() const { return value_.get(); }

    // the data of the array, read to the host
    std::vector<double> data() const override {
        const py::gil_scoped_acquire gil;
        using Host = py::array_t<double, py::array::c_style | py::array::forcecast>;
        // the entries of the array as host numbers
        const auto host = Host::ensure(backend_->call("to_host", array()));
        if (!host || host.size() != shape.numel()) {
            CORA_FAIL(Error::wrong_value, "backend '" + backend_->name() +
                                              "': to_host returned no array of the tensor's size");
        }
        return std::vector<double>(host.data(), host.data() + host.size());
    }
    // moving and casting
    Ptr to(Device target) const override {
        const py::gil_scoped_acquire gil;
        return backend_->wrap(backend_->call("to_device", array(), target.name()), shape, dtype,
                              target, "to_device");
    }
    Ptr to(DType target) const override {
        const py::gil_scoped_acquire gil;
        return backend_->wrap(backend_->call("to_dtype", array(), dtype_name(target)), shape,
                              target, device, "to_dtype");
    }
    // construction, like this array
    Ptr like(const double *values, const Shape &s) const override {
        const py::gil_scoped_acquire gil;
        const py::array_t<double> flat(static_cast<py::ssize_t>(s.numel()), values);
        return run("like", s, flat, aux_tuple(s));
    }
    Ptr full(const Shape &s, double value) const override {
        const py::gil_scoped_acquire gil;
        return run("full", s, aux_tuple(s), value);
    }
    Ptr arange(int64_t n) const override {
        const py::gil_scoped_acquire gil;
        return run("arange", Shape{n}, n);
    }

    // gradients: an array that has requires_grad (a torch tensor) says it itself, others have none
    bool requires_grad() const override {
        const py::gil_scoped_acquire gil;
        return py::bool_(py::getattr(array(), "requires_grad", py::bool_(false)));
    }
    Ptr detach() const override {
        if (!requires_grad()) {
            return self();
        }
        const py::gil_scoped_acquire gil;
        return backend_->wrap(array().attr("detach")(), shape, dtype, device, "detach");
    }

    // elementwise
    Ptr binary(Binary op, const Impl &o) const override {
        const py::gil_scoped_acquire gil;
        return run(kBinary[static_cast<std::size_t>(op)], aux_broadcast(shape, o.shape),
                   of(o).array());
    }
    Ptr scalar(Binary op, double s, bool scalar_first) const override {
        const py::gil_scoped_acquire gil;
        const Ptr number = full(Shape{}, s);
        return scalar_first ? static_cast<const PyTensor &>(*number).binary(op, *this)
                            : binary(op, *number);
    }
    Ptr unary(Unary op) const override {
        const py::gil_scoped_acquire gil;
        return run(kUnary[static_cast<std::size_t>(op)], shape);
    }
    Ptr where(const Impl &a, const Impl &b) const override {
        const py::gil_scoped_acquire gil;
        const auto ab = aux_broadcast(a.shape, b.shape);
        return run("where", ab ? aux_broadcast(shape, *ab) : std::nullopt, of(a).array(),
                   of(b).array());
    }

    // reductions: the result has the axis removed, or of size one
    Ptr reduce(Reduce op, int axis, bool keepdims) const override {
        const py::gil_scoped_acquire gil;
        std::vector<int64_t> sizes(shape.begin(), shape.begin() + shape.size());
        if (keepdims) {
            sizes[static_cast<std::size_t>(axis)] = 1;
        } else {
            sizes.erase(sizes.begin() + axis);
        }
        return run(kReduce[static_cast<std::size_t>(op)], Shape(sizes), axis, keepdims);
    }
    Ptr cumsum(int axis) const override {
        const py::gil_scoped_acquire gil;
        return run("cumsum", shape, axis);
    }

    // shape and selection: the shape of the result is known here, and checked by wrap
    Ptr reshape(const Shape &s) const override {
        const py::gil_scoped_acquire gil;
        return run("reshape", s, aux_tuple(s));
    }
    Ptr permute_dims(const std::vector<int> &axes) const override {
        const py::gil_scoped_acquire gil;
        std::vector<int64_t> sizes;
        sizes.reserve(axes.size());
        for (const int a : axes) {
            sizes.push_back(shape[a]);
        }
        return run("permute_dims", Shape(sizes), py::cast(axes));
    }
    Ptr broadcast_to(const Shape &s) const override {
        const py::gil_scoped_acquire gil;
        return run("broadcast_to", s, aux_tuple(s));
    }
    Ptr slice(int axis, int64_t start, int64_t stop, int64_t step) const override {
        const py::gil_scoped_acquire gil;
        std::vector<int64_t> sizes(shape.begin(), shape.begin() + shape.size());
        sizes[static_cast<std::size_t>(axis)] = (stop - start + step - 1) / step;
        return run("slice", Shape(sizes), axis, start, stop, step);
    }
    // selection by indices, which are tensors of this dtype
    Ptr take(const Impl &idx, int axis) const override {
        const py::gil_scoped_acquire gil;
        std::vector<int64_t> sizes(shape.begin(), shape.begin() + shape.size());
        // one entry along the axis per index
        sizes[static_cast<std::size_t>(axis)] = idx.shape.numel();
        return run("take", Shape(sizes), of(idx).array(), axis);
    }
    Ptr take_along_axis(const Impl &idx, int axis) const override {
        const py::gil_scoped_acquire gil;
        // the shape of the tensor with the length of the indices along the axis, broadcast to them
        std::vector<int64_t> sizes(shape.begin(), shape.begin() + shape.size());
        sizes[static_cast<std::size_t>(axis)] = idx.shape[axis];
        return run("take_along_axis", aux_broadcast(Shape(sizes), idx.shape), of(idx).array(),
                   axis);
    }
    Ptr concat(std::span<const Impl *const> parts, int axis) const override {
        const py::gil_scoped_acquire gil;
        py::list arrays;
        std::vector<int64_t> sizes(shape.begin(), shape.begin() + shape.size());
        sizes[static_cast<std::size_t>(axis)] = 0;
        for (const Impl *p : parts) {
            arrays.append(of(*p).array());
            sizes[static_cast<std::size_t>(axis)] += p->shape[axis];
        }
        return backend_->wrap(backend_->call("concat", arrays, axis), Shape(sizes), dtype, device,
                              "concat");
    }
    Ptr argsort(int axis, bool descending) const override {
        const py::gil_scoped_acquire gil;
        return run("argsort", shape, axis, descending);
    }

    // linear algebra: a matrix product, a solve and the factorizations
    Ptr matmul(const Impl &o) const override {
        const py::gil_scoped_acquire gil;
        return run("matmul", product(o), of(o).array());
    }
    Ptr solve(const Impl &b) const override {
        const py::gil_scoped_acquire gil;
        return run("solve", std::nullopt, of(b).array());
    }
    // factorizations, as the core of Tensor defines them
    Ptr cholesky() const override {
        const py::gil_scoped_acquire gil;
        return run("cholesky", shape);
    }
    std::pair<Ptr, Ptr> qr() const override {
        const py::gil_scoped_acquire gil;
        const auto parts = several("qr", 2);
        return {parts[0], parts[1]};
    }
    std::array<Ptr, 3> svd() const override {
        const py::gil_scoped_acquire gil;
        const auto parts = several("svd", 3);
        return {parts[0], parts[1], parts[2]};
    }
    std::pair<Ptr, Ptr> eigh() const override {
        const py::gil_scoped_acquire gil;
        const auto parts = several("eigh", 2);
        return {parts[0], parts[1]};
    }

  private:
    /// The array of an operand of this backend, which Tensor has checked.
    static const PyTensor &of(const Impl &o) { return static_cast<const PyTensor &>(o); }

    /// The result of the method on this array and the arguments, checked against the shape.
    template <class... A>
    Ptr run(const char *method, const std::optional<Shape> &expected, A &&...args) const {
        return backend_->wrap(backend_->call(method, array(), std::forward<A>(args)...), expected,
                              dtype, device, method);
    }

    /// The shape of the matrix product with `o`, none if it does not fit.
    std::optional<Shape> product(const Impl &o) const {
        if (shape.size() < 2 || o.shape.size() < 2 ||
            shape[shape.size() - 1] != o.shape[o.shape.size() - 2]) {
            return std::nullopt;
        }
        const std::vector<int64_t> left(shape.begin(), shape.begin() + shape.size() - 2);
        const std::vector<int64_t> right(o.shape.begin(), o.shape.begin() + o.shape.size() - 2);
        const auto batch = aux_broadcast(Shape(left), Shape(right));
        if (!batch) {
            return std::nullopt;
        }
        std::vector<int64_t> sizes(batch->begin(), batch->begin() + batch->size());
        sizes.push_back(shape[shape.size() - 2]);
        sizes.push_back(o.shape[o.shape.size() - 1]);
        return Shape(sizes);
    }

    /// The `count` arrays that a factorization returns.
    std::vector<Ptr> several(const char *method, std::size_t count) const {
        const py::object result = backend_->call(method, array());
        const auto parts = py::cast<py::tuple>(result);
        if (parts.size() != count) {
            CORA_FAIL(Error::wrong_value, "backend '" + backend_->name() + "': " + method +
                                              " returned " + std::to_string(parts.size()) +
                                              " arrays, not " + std::to_string(count));
        }
        std::vector<Ptr> out;
        for (const py::handle &p : parts) {
            out.push_back(backend_->wrap(py::reinterpret_borrow<py::object>(p), std::nullopt, dtype,
                                         device, method));
        }
        return out;
    }

    Owned value_;
    const PythonBackend *backend_;
};

Tensor::Ptr PythonBackend::wrap(py::object value, const std::optional<Shape> &shape, DType dtype,
                                const Device &device, const char *what) const {
    // 1. what the array is, as the backend says
    const py::gil_scoped_acquire gil;
    const py::tuple described = call("describe", value);
    const Shape actual = aux_shape(described[0]);
    const std::string kind = py::cast<std::string>(described[1]);
    // 2. it must be float64 or float32, the one that was expected, on the expected device
    const std::string prefix =
        std::string("the method ") + what + " of the backend '" + name() + "' returned ";
    if (kind != dtype_name(dtype)) {
        CORA_FAIL(Error::wrong_value,
                  prefix + "an array of dtype " + kind + ", expected " + dtype_name(dtype));
    }
    const Device where = parse_device(py::cast<std::string>(described[2]));
    if (where != device) {
        CORA_FAIL(Error::wrong_value,
                  prefix + "an array on device " + where.name() + ", expected " + device.name());
    }
    // 3. and, where it is known, of the expected shape
    if (shape && *shape != actual) {
        CORA_FAIL(Error::wrong_value, prefix + "an array of shape " + aux_text(actual) +
                                          ", expected " + aux_text(*shape));
    }
    return std::make_shared<PyTensor>(std::move(value), *this, actual, dtype, where);
}

Tensor::Ptr PythonBackend::adopt(const py::handle &array) const {
    // an array of another dtype (integers, bools) is made float64, as numpy arrays are
    const py::gil_scoped_acquire gil;
    py::object value = py::reinterpret_borrow<py::object>(array);
    py::tuple described = call("describe", value);
    std::string kind = py::cast<std::string>(described[1]);
    if (kind != "float64" && kind != "float32") {
        value = call("to_dtype", value, "float64");
        described = call("describe", value);
        kind = py::cast<std::string>(described[1]);
    }
    const DType dtype = kind == "float32" ? DType::float32 : DType::float64;
    return wrap(value, std::nullopt, dtype, parse_device(py::cast<std::string>(described[2])),
                "describe");
}

Tensor::Ptr PythonBackend::make(const std::vector<double> &data, const Shape &shape,
                                const std::string &device, DType dtype) const {
    // the host numbers become an array of the library, on the device asked for
    const py::gil_scoped_acquire gil;
    const std::string where = device.empty() ? device_ : device;
    const py::array_t<double> flat(static_cast<py::ssize_t>(data.size()), data.data());
    return wrap(call("asarray", flat, aux_tuple(shape), dtype_name(dtype), where), shape, dtype,
                parse_device(where), "asarray");
}

/// The array type of a registered class: the arrays that convert.h hands to it.
struct ArrayEntry {
    std::string name;
    std::shared_ptr<Owned> type;
    bool live;
};

/// The registered array types; never destroyed, as the registry of backends.
std::pair<std::mutex &, std::vector<ArrayEntry> &> aux_entries() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, as the registry
    static auto &mutex = *new std::mutex;
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, as the registry
    static auto &entries = *new std::vector<ArrayEntry>;
    return {mutex, entries};
}

/// The name of the newest live registration whose array type the object belongs to, if any. The
/// mutex is never held while Python runs (an isinstance can run Python code and let go of the GIL).
std::optional<std::string> aux_owner(const py::handle &o) {
    // 1. a copy of the live entries, newest first, taken under the mutex
    std::vector<std::pair<std::string, std::shared_ptr<Owned>>> live;
    {
        auto [mutex, entries] = aux_entries();
        const std::lock_guard<std::mutex> lock(mutex);
        for (const ArrayEntry &entry : std::ranges::reverse_view(entries)) {
            if (entry.live) {
                live.emplace_back(entry.name, entry.type);
            }
        }
    }
    // 2. the first array type the object is an instance of; no error stays pending between calls
    for (const auto &[name, type] : live) {
        const int is = PyObject_IsInstance(o.ptr(), type->get().ptr());
        if (is < 0) {
            PyErr_Clear();
        } else if (is == 1) {
            return name;
        }
    }
    return std::nullopt;
}

/// The backend written in Python that is registered as `name`.
const PythonBackend &aux_backend(const std::string &name) {
    return static_cast<const PythonBackend &>(backend(name));
}

/// Registers the class `cls` as the backend `name` with the factory of its instances.
uint8_t aux_register(const std::string &name, const py::object &cls, const py::object &array_type,
                     const std::string &description, const std::vector<std::string> &devices,
                     const std::vector<std::string> &options, bool replace) {
    // 1. the device types of the class
    for (const std::string &d : devices) {
        if (d != "cpu" && d != "gpu" && d.rfind("cuda", 0) != 0) {
            device_type(d);
        }
    }
    // 2. the factory: an instance of the class per spec, with its device and options
    const auto owned = std::make_shared<Owned>(cls);
    const BackendFactory factory = [owned, name](const BackendSpec &spec) {
        const py::gil_scoped_acquire gil;
        try {
            py::tuple given(spec.options.size());
            for (std::size_t i = 0; i < spec.options.size(); ++i) {
                given[i] = spec.options[i];
            }
            return std::shared_ptr<Tensor::Backend>(
                std::make_shared<PythonBackend>(owned->get()(spec.device, given)));
        } catch (py::error_already_set &e) {
            aux_raise(e, "the backend '" + name + "'");
        }
    };
    // 3. registered (a taken name is an error here); "torch" fills torch's reserved id
    const BackendDoc doc{description, devices, options};
    const uint8_t id = name == "torch" ? register_torch_backend(factory, doc)
                                       : register_backend(name, factory, doc, replace);
    // 4. the array type, the newest registration of the name first
    auto [mutex, entries] = aux_entries();
    const std::lock_guard<std::mutex> lock(mutex);
    for (ArrayEntry &e : entries) {
        e.live = e.live && e.name != name;
    }
    entries.push_back({name, std::make_shared<Owned>(array_type), true});
    python_backends_flag.store(true, std::memory_order_relaxed);
    return id;
}

/// The Python function `_current_python_backend`.
py::object aux_current_python_backend() {
    const auto *b = dynamic_cast<const PythonBackend *>(&backend());
    return b ? b->self() : py::none();
}

/// The Python function `_add_in_threads`.
auto aux_add_in_threads(const py::object &a, const py::object &b, int n) {
    const Tensor x = tensor_of(a, "a"), y = tensor_of(b, "b");
    std::vector<Tensor> results(static_cast<std::size_t>(n));
    {
        const py::gil_scoped_release release;
        std::vector<std::thread> pool;
        pool.reserve(results.size());
        for (int i = 0; i < n; ++i) {
            pool.emplace_back([&, i] { results[static_cast<std::size_t>(i)] = x + y; });
        }
        for (std::thread &t : pool) {
            t.join();
        }
    }
    py::list out;
    for (const Tensor &r : results) {
        out.append(values(r));
    }
    return out;
}

} // namespace

namespace cora::python {

std::optional<Tensor> python_array_tensor(const py::handle &o) {
    // the registration that owns the array type, then its tensor
    const std::optional<std::string> owner = aux_owner(o);
    if (!owner) {
        return std::nullopt;
    }
    return Tensor(aux_backend(*owner).adopt(o));
}

bool python_torch_registered() {
    // the registration of torch is one written in Python
    const auto list = backends();
    const bool torch =
        std::ranges::any_of(list, [](const BackendInfo &b) { return b.name == "torch"; });
    return torch && dynamic_cast<const PythonBackend *>(&backend("torch")) != nullptr;
}

std::optional<py::object> python_array_of(const Tensor &t) {
    // a tensor of a backend written in Python holds its array
    const auto *own = dynamic_cast<const PyTensor *>(&t.impl());
    if (own == nullptr) {
        return std::nullopt;
    }
    return own->array();
}

} // namespace cora::python


// ===========================================  MAIN  =========================================== //

void bind_backend(py::module_ &m) {
    // Backends ------------------------------------------------------------------------------------

    m.def("_register_backend", &aux_register, py::arg("name"), py::arg("cls"),
          py::arg("array_type"), py::arg("description"), py::arg("devices"), py::arg("options"),
          py::arg("replace"), "Registers a class written in Python as a backend");
    m.def("_current_python_backend", &aux_current_python_backend,
          "The instance of this thread's backend if it is written in Python, else None");
    m.def("_add_in_threads", &aux_add_in_threads, py::arg("a"), py::arg("b"), py::arg("n"),
          "Adds two arrays in n threads of the library; the GIL is free meanwhile (for the tests)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
