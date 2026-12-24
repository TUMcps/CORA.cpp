// tensor - CoraTensor, the one array type that sets, dynamics and networks are written against
//
// A Tensor wraps a matrix library (Eigen, libtorch, lean) behind one operation set, named after
// the Python Array API standard, so an algorithm is written once and runs on all of them.
//
// The data decides. Every tensor carries its backend, device and dtype, and an operation runs
// where its operands live; operands of different backends, devices or dtypes are an error that
// names both. Library code makes new tensors only like an operand (zeros_like, eye_like, like);
// the current backend (BackendScope, set_default_backend, CORACPP_BACKEND) applies only where
// numbers become a tensor with no tensor to follow (Tensor({{1, 2}}), Tensor::zeros(shape)).
//
// A backend implements the core operations of Tensor::Impl (ops.def, docs/tensor.md); the derived
// ones have portable defaults (src/global/tensor/) that a backend may override. Storage is shared
// and immutable to users; an operation on an rvalue tensor that alone owns its memory may reuse it.
//
// Syntax:
//           T = Tensor({x1, x2, ...});
//           T = Tensor({{x11, x12, ...}, {x21, x22, ...}});
//           T = Tensor::from_data(data, shape);
//           T = Tensor::from_data(data, shape, device);
//           T = Tensor::from_data(data, shape, device, dtype);
//           T = Tensor::zeros(shape);
//           T = Tensor::ones(shape);
//           T = Tensor::eye(n);
//           T = Tensor::like(other, data, shape);
//           BackendScope scope(backend);
//
// Inputs:
//           x - an entry of a vector (n), x1, x2, ... in a list
//           row - the entries of one row of a matrix (n, m), in braces
//           data - the entries as host numbers, row-major
//           shape - the sizes of the axes, the product is the number of entries
//           device - the device: "cpu", "gpu" or "cuda:1"; default the backend's own device
//           dtype - the number type, DType::float64 (default) or DType::float32
//           n - the size of the identity
//           other - a tensor whose backend, device and dtype the new one takes
//           backend - the backend that new tensors are made on within the scope:
//             "eigen" (default)   the Eigen library on the CPU
//             "lean"              the reference backend of the CORALean oracle
//             "torch"             libtorch on the CPU, in a build with libtorch
//             "torch:cuda"        libtorch on CUDA device 0, "torch:cuda:<i>" device i
//
// Outputs:
//           T - a tensor (..., n, m) of the shape given; a vector is (n), a matrix is (n, m)
//
// Layout:
//           row-major, the last two axes are the matrix (..., rows, cols); in a matrix operation a
//           vector is a column (n, 1). Leading axes are batches on every backend and broadcast as
//           in numpy.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>


/// Marks a raw-number entry point: a function that makes tensors from host numbers on the current
/// backend (Tensor::zeros, from_data, Tensor({...})) because no tensor is there to follow, as a
/// random set or an oracle's answer. The conventions test allows that only in functions so marked.
#define CORA_FROM_NUMBERS

namespace cora {

// Shape, DType, Device ----------------------------------------------------------------------------

/// The sizes of the axes of a tensor, held inline (at most kMaxRank axes).
class Shape {
  public:
    /// The largest number of axes.
    static constexpr int kMaxRank = 8;

    /// The empty shape of a scalar.
    Shape() = default;

    /// The shape of the given sizes.
    Shape(std::initializer_list<int64_t> sizes) {
        for (const int64_t d : sizes) {
            push_back(d);
        }
    }

    /// The shape of the given sizes.
    Shape(const std::vector<int64_t> &sizes) {
        for (const int64_t d : sizes) {
            push_back(d);
        }
    }

    /// The number of axes.
    int64_t size() const { return rank_; }

    /// Whether the shape has no axes.
    bool empty() const { return rank_ == 0; }

    /// The size of the axis i.
    int64_t operator[](int64_t i) const { return d_[i]; }

    /// The size of the axis i, to change it.
    int64_t &operator[](int64_t i) { return d_[i]; }

    /// The size of the last axis.
    int64_t back() const { return d_[rank_ - 1]; }

    /// The size of the last axis, to change it.
    int64_t &back() { return d_[rank_ - 1]; }

    /// The first size.
    const int64_t *begin() const { return d_; }

    /// The end of the sizes.
    const int64_t *end() const { return d_ + rank_; }
    /// Drops the last axis (the shape must have one).
    void pop_back() { --rank_; }

    /// Appends an axis of size v.
    void push_back(int64_t v) {
        if (rank_ == kMaxRank) {
            aux_too_many_axes();
        }
        // append the size of the next axis
        d_[rank_++] = v;
    }
    /// The product of the sizes: the number of entries.
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t i = 0; i < rank_; ++i) {
            n *= d_[i];
        }
        return n;
    }

    /// The sizes as a vector.
    operator std::vector<int64_t>() const { return {begin(), end()}; }
    friend bool operator==(const Shape &a, const Shape &b) {
        if (a.rank_ != b.rank_) {
            return false;
        }
        for (int64_t i = 0; i < a.rank_; ++i) {
            if (a.d_[i] != b.d_[i]) {
                return false;
            }
        }
        return true;
    }
    friend bool operator!=(const Shape &a, const Shape &b) { return !(a == b); }
    friend bool operator==(const Shape &a, const std::vector<int64_t> &b) { return a == Shape(b); }
    friend bool operator!=(const Shape &a, const std::vector<int64_t> &b) { return !(a == b); }

  private:
    [[noreturn]] static void aux_too_many_axes();
    int64_t d_[kMaxRank] = {};
    int64_t rank_ = 0;
};

/// The number type of the entries.
enum class DType : uint8_t {
    /// Double precision.
    float64,
    /// Single precision.
    float32,
};

/// "float64" or "float32".
const char *dtype_name(DType dtype);

/// Where the entries live: the CPU, CUDA device `index`, or a device of a type that a backend
/// made with device_type(name) ("npu:1"). A Device is two bytes, compared and copied as cheaply as
/// an integer.
struct Device {
    /// The kind of device: the two built-in ones, then the values that device_type hands out.
    enum class Type : uint8_t {
        /// The CPU.
        cpu,
        /// A CUDA device.
        cuda,
    };
    /// The kind of the device.
    Type type = Type::cpu;
    /// The index of the device among those of its type.
    int8_t index = 0;

    /// The name of the device: "cpu", "cuda:0", "npu" (index 0) or "npu:1".
    std::string name() const;
    friend bool operator==(Device a, Device b) { return a.type == b.type && a.index == b.index; }
    friend bool operator!=(Device a, Device b) { return !(a == b); }
};


/// The device type of a name, made on its first use: a backend defines the device types of its own
/// by name ("npu"), and the same name gives the same type everywhere. "cpu" and "cuda" give the
/// built-in types. A name is letters, digits and '_', starting with a letter; at most 256 exist.
Device::Type device_type(const std::string &name);

/// The device of a name: "" or "cpu", "gpu" or "cuda" (device 0), "cuda:1", or a device type made
/// with device_type, "npu" or "npu:1". An unknown name raises Error::wrong_value.
Device parse_device(const std::string &name);


// Operation Table ---------------------------------------------------------------------------------

/// Whether gradients pass an operation: everywhere, piecewise (the branch taken, held fixed), or
/// not at all (on torch the result is detached, with a warning; an error under GradientsScope).
enum class Gradient : uint8_t {
    /// The operation has a gradient everywhere.
    differentiable,
    /// The operation has a gradient almost everywhere.
    piecewise,
    /// The operation has no gradient.
    not_differentiable,
};

/// core: every backend implements it; derived: a portable default; fused: a derived hot spot.
enum class OpKind : uint8_t {
    /// A primitive of the backends.
    core,
    /// An operation that is built from the primitives.
    derived,
    /// An operation that a backend fuses into one.
    fused,
};

/// How Eigen's and torch's results agree with the lean backend's (see ops.def).
enum class Agreement : uint8_t {
    /// The backends agree exactly.
    exact,
    /// The backends agree up to a few units in the last place.
    ulp,
    /// The backends agree up to the rounding of a sum.
    sum,
    /// The backends agree up to the rounding of a norm.
    norm,
};

/// The operations, in the order of ops.def.
enum class TensorOp : uint16_t {
#define CORA_TENSOR_OP(name, kind, gradient, agreement, k, summary) name,
#include "cora/global/tensor/ops.def"
#undef CORA_TENSOR_OP
};

/// The number of operations.
inline constexpr std::size_t kOpCount = 0
// NOLINTNEXTLINE(bugprone-macro-parentheses): +1 is a term of the sum over ops.def, not an operand
#define CORA_TENSOR_OP(name, kind, gradient, agreement, k, summary) +1
#include "cora/global/tensor/ops.def"
#undef CORA_TENSOR_OP
    ;

/// One row of ops.def.
struct OpInfo {
    /// The name of the operation.
    const char *name;
    /// Whether the operation is a primitive, built from primitives or fused.
    OpKind kind;
    /// What the gradient of the operation is.
    Gradient gradient;
    /// How closely the backends agree on the operation.
    Agreement agreement;
    int k; ///< the factor of the agreement bound
    /// A summary of the operation.
    const char *summary;
};

/// Every operation of Tensor, as ops.def lists them.
const std::vector<OpInfo> &tensor_ops();

/// The description of an operation of the tensor.
const OpInfo &op_info(TensorOp op);

/// Makes a not_differentiable operation given tensors that need gradients an error rather than a
/// warning, on this thread until the scope ends (Python: `with cora.strict_gradients():`).
class GradientsScope {
  public:
    /// Enables strict gradients in the scope, or the lenient ones.
    explicit GradientsScope(bool strict = true);

    /// Restores the gradient mode that was set before.
    ~GradientsScope();

    /// A scope cannot be copied.
    GradientsScope(const GradientsScope &) = delete;

    /// A scope cannot be assigned.
    GradientsScope &operator=(const GradientsScope &) = delete;

  private:
    bool previous_;
};


// Tensor ------------------------------------------------------------------------------------------

/// A 2-D convolution as ONNX's Conv: the strides and dilations (height, width), the zero padding
/// (top, left, bottom, right) and the groups of the channels.
struct TensorConvSpec {
    /// The stride of the convolution.
    std::array<int64_t, 2> stride{1, 1};

    /// The dilation of the convolution.
    std::array<int64_t, 2> dilation{1, 1};

    /// The padding of the convolution: top, left, bottom, right.
    std::array<int64_t, 4> pads{0, 0, 0, 0};
    /// The number of groups of the convolution.
    int64_t groups = 1;
};

/// The one array type that sets, dynamics and networks are written against: a dense array of
/// doubles or floats of any rank.
class Tensor {
  public:
    /// The elementwise operations of two operands.
    enum class Binary : uint8_t {
        /// The sum.
        add,
        /// The difference.
        subtract,
        /// The product.
        multiply,
        /// The quotient.
        divide,
        /// The power.
        pow,
        /// The maximum.
        maximum,
        /// The minimum.
        minimum,
        /// The remainder.
        remainder,
        /// The two-argument arctangent.
        atan2,
        /// The equality test.
        equal,
        /// The inequality test.
        not_equal,
        /// The less-than test.
        less,
        /// The less-or-equal test.
        less_equal,
        /// The greater-than test.
        greater,
        /// The greater-or-equal test.
        greater_equal
    };
    /// The elementwise functions.
    enum class Unary : uint8_t {
        /// The negative.
        negative,
        /// The absolute value.
        abs,
        /// The sign.
        sign,
        /// The floor.
        floor,
        /// The ceiling.
        ceil,
        /// The rounded value.
        round,
        /// The square root.
        sqrt,
        /// The exponential.
        exp,
        /// The natural logarithm.
        log,
        // the trigonometric and hyperbolic functions
        sin,
        /// The cosine.
        cos,
        /// The tangent.
        tan,
        /// The arcsine.
        asin,
        /// The arccosine.
        acos,
        /// The arctangent.
        atan,
        /// The hyperbolic sine.
        sinh,
        /// The hyperbolic cosine.
        cosh,
        /// The hyperbolic tangent.
        tanh,
        /// The inverse hyperbolic sine.
        asinh,
        /// The inverse hyperbolic cosine.
        acosh,
        /// The inverse hyperbolic tangent.
        atanh,
        /// The test for NaN.
        isnan,
        /// The test for infinity.
        isinf,
        /// The test for finiteness.
        isfinite
    };
    /// The reductions along an axis.
    enum class Reduce : uint8_t {
        /// The sum along an axis.
        sum,
        /// The product along an axis.
        prod,
        /// The maximum along an axis.
        max,
        /// The minimum along an axis.
        min,
        /// The index of the maximum along an axis.
        argmax,
        /// The index of the minimum along an axis.
        argmin,
    };
    /// The norms of matrix_norm and vector_norm.
    enum class Norm : uint8_t {
        /// The 1-norm.
        one,
        /// The 2-norm.
        two,
        /// The infinity norm.
        inf,
        /// The Frobenius norm.
        fro,
    };
    /// The spec of conv2d and conv_transpose2d.
    using ConvSpec = TensorConvSpec;

    struct Impl;
    /// A shared pointer to the implementation of a tensor.
    using Ptr = std::shared_ptr<const Impl>;


    // The backends --------------------------------------------------------------------------------

    /// What a backend implements: the core operations (pure virtual) and, optionally, faster
    /// versions of the derived ones, which must agree with the defaults (see ops.def). Operands
    /// of a binary operation belong to one backend, device and dtype; Tensor checks that.
    struct Impl : std::enable_shared_from_this<Impl> {
        /// A shared pointer to the implementation of a tensor.
        using Ptr = Tensor::Ptr;

        /// The implementation of the given shape, type, device and backend.
        Impl(const Shape &size, DType type, Device place, uint8_t owner)
            : shape(size), dtype(type), device(place), backend(owner) {}

        /// Deletes an implementation through a pointer to the base.
        virtual ~Impl() = default;

        /// The shape of the tensor.
        Shape shape;
        /// The number type of the entries.
        DType dtype;
        /// The device that the entries live on.
        Device device;
        /// The id of the backend (Backend::id), which the operand checks compare.
        uint8_t backend;

        /// A shared pointer to this implementation.
        Ptr self() const { return shared_from_this(); }

        // Core: construction and access
        virtual std::vector<double> data() const = 0;

        /// The tensor on another device.
        virtual Ptr to(Device device) const = 0;

        /// The tensor in another number type.
        virtual Ptr to(DType dtype) const = 0;
        /// Host values (row-major) of `shape` on this backend, device and dtype.
        virtual Ptr like(const double *values, const Shape &shape) const = 0;

        /// A tensor of a shape that holds one value.
        virtual Ptr full(const Shape &shape, double value) const = 0;

        /// The entries 0, 1, ..., n - 1.
        virtual Ptr arange(int64_t n) const = 0;

        /// Whether the tensor takes part in a gradient computation.
        virtual bool requires_grad() const { return false; }

        /// The tensor without its gradient history.
        virtual Ptr detach() const { return self(); }

        /// The tensor whose gradient cannot be differentiated again (an error).
        virtual Ptr once_differentiable() const { return self(); }

        // Core: elementwise, broadcast as in numpy
        virtual Ptr binary(Binary op, const Impl &o) const = 0;
        /// op(x, s), or op(s, x) when `scalar_first`.
        virtual Ptr scalar(Binary op, double s, bool scalar_first) const = 0;

        /// The elementwise unary operation op.
        virtual Ptr unary(Unary op) const = 0;
        /// a where this (the condition) is nonzero, else b.
        virtual Ptr where(const Impl &a, const Impl &b) const = 0;
        /// The same in place, when this tensor's memory can be reused (it owns it alone, and the
        /// result has its shape and dtype); false otherwise. Called only for a unique owner.
        virtual bool binary_inplace(Binary, const Impl &) { return false; }

        /// Applies a binary operation with a number in place, if the backend can; false if not.
        virtual bool scalar_inplace(Binary, double, bool) { return false; }

        /// Applies a unary operation in place, if the backend can; false if not.
        virtual bool unary_inplace(Unary) { return false; }

        // Core: reductions
        virtual Ptr reduce(Reduce op, int axis, bool keepdims) const = 0;

        /// The cumulative sum along an axis.
        virtual Ptr cumsum(int axis) const = 0;

        // Core: shape and selection
        virtual Ptr reshape(const Shape &shape) const = 0;

        /// The tensor with its axes permuted.
        virtual Ptr permute_dims(const std::vector<int> &axes) const = 0;

        /// The tensor broadcast to a shape.
        virtual Ptr broadcast_to(const Shape &shape) const = 0;

        /// The slice of an axis from start to stop with a step.
        virtual Ptr slice(int axis, int64_t start, int64_t stop, int64_t step) const = 0;
        /// The entries at `idx` (a 1-D tensor of indices) along `axis`.
        virtual Ptr take(const Impl &idx, int axis) const = 0;

        /// The entries picked along an axis by an index tensor.
        virtual Ptr take_along_axis(const Impl &idx, int axis) const = 0;
        /// All the parts (this one first) joined along `axis`.
        virtual Ptr concat(std::span<const Impl *const> parts, int axis) const = 0;

        /// The indices that sort an axis.
        virtual Ptr argsort(int axis, bool descending) const = 0;

        // Core: linear algebra, batched
        virtual Ptr matmul(const Impl &o) const = 0;

        /// The solution of the linear system with the right-hand side b.
        virtual Ptr solve(const Impl &b) const = 0;

        /// The Cholesky factor.
        virtual Ptr cholesky() const = 0;

        /// The QR decomposition.
        virtual std::pair<Ptr, Ptr> qr() const = 0;

        /// The singular value decomposition.
        virtual std::array<Ptr, 3> svd() const = 0;

        /// The eigendecomposition of a symmetric matrix.
        virtual std::pair<Ptr, Ptr> eigh() const = 0;

        // Derived: defaults made of core operations (src/global/tensor/derived.cpp)
        virtual Ptr expm() const;

        /// The tensor sorted along an axis.
        virtual Ptr sort(int axis, bool descending) const;

        /// The k largest or smallest entries along an axis, and their indices.
        virtual std::pair<Ptr, Ptr> topk(int64_t k, int axis, bool largest) const;

        /// The Kronecker product with another tensor.
        virtual Ptr kron(const Impl &o) const;

        /// A matrix norm.
        virtual Ptr matrix_norm(Norm ord) const;

        /// A vector norm along an axis.
        virtual Ptr vector_norm(Norm ord, int axis, bool keepdims) const;

        /// The diagonal of a matrix, or the matrix of a diagonal.
        virtual Ptr diag() const;

        /// The convolution with a kernel.
        virtual Ptr conv2d(const Impl &kernel, const ConvSpec &spec) const;

        /// The transposed convolution with a kernel, with an output size.
        virtual Ptr conv_transpose2d(const Impl &kernel, const std::array<int64_t, 2> &size,
                                     const ConvSpec &spec) const;

        // Fused: one specification each, in the lean backend's order (src/global/tensor/fused.cpp)
        virtual std::pair<Ptr, Ptr> zonotope_linear_map(const Impl &c, const Impl &G) const;

        /// The image of a zonotope's generators under an interval map.
        virtual std::pair<Ptr, Ptr> zonotope_interval_map(const Impl &sup, const Impl &c,
                                                          const Impl &G) const;

        /// The linear combination of two zonotopes' generators.
        virtual std::pair<Ptr, Ptr> zonotope_linear_combination(const Impl &G1, const Impl &c2,
                                                                const Impl &G2) const;

        /// The product of an interval matrix and a matrix.
        virtual std::pair<Ptr, Ptr> interval_matmul(const Impl &sup, const Impl &M) const;

        /// The product of a matrix and an interval matrix.
        virtual std::pair<Ptr, Ptr> matmul_interval(const Impl &inf, const Impl &sup) const;

        /// The split of the generators into the k largest and the rest, as Girard's reduction needs
        /// it.
        virtual std::pair<Ptr, Ptr> girard_split(int64_t keep) const;

        /// The sum of the absolute values of all entries.
        virtual Ptr abs_sum() const;

        /// The sum of the absolute values of every row.
        virtual Ptr abs_sum_rows() const;


        // The matrix exponential ------------------------------------------------------------------

        /// `value`, which is the matrix exponential of this tensor computed elsewhere, with the
        /// hand-written backward pass of expm if the backend uses one, else as it is.
        virtual Ptr expm_value(const Ptr &value) const { return value; }
    };


    // The backend factory -------------------------------------------------------------------------

    /// Makes the tensors of one backend from host numbers. A backend is registered by name
    /// (backend_registry.h); the registry sets its name and id after it is made.
    struct Backend {
        /// Deletes a backend through a pointer to the base.
        virtual ~Backend() = default;

        /// The id that the registry gave the backend: the `backend` of every tensor it makes.
        uint8_t id() const { return id_; }

        /// The name that the backend is registered under.
        const std::string &name() const { return name_; }

        /// The default device of the backend: "cpu", or e.g. "cuda:0" on a libtorch backend.
        virtual std::string default_device() const { return "cpu"; }
        /// Whether its operations may run in several library threads at once; a backend that
        /// takes a lock of the caller (the GIL) says no, and algorithms then start no threads.
        virtual bool allows_threads() const { return true; }

        /// Row-major `data` of `shape` on `device` (empty: the backend's default device).
        virtual Ptr make(const std::vector<double> &data, const Shape &shape,
                         const std::string &device, DType dtype) const = 0;

      protected:
        /// A backend whose name and id the registry sets after it is made.
        Backend() = default;

        /// A backend that is made outside the registry, with the name and id it will have there.
        Backend(uint8_t id, std::string name) : id_(id), name_(std::move(name)) {}

      private:
        friend struct PrivBackendAccess;
        uint8_t id_ = 0;
        std::string name_;
    };

    /// One number of a vector. It makes `{{1}, {2}}` read as two rows, not two vectors of one.
    struct Entry {
        /// The value of the entry.
        double value;

        /// An entry of a value.
        Entry(double v) : value(v) {}
    };

    // Construction from numbers, on the current backend -------------------------------------------

    /// The empty tensor, which holds no data.
    Tensor() = default;

    /// The tensor of an implementation.
    explicit Tensor(Ptr impl) : impl_(std::move(impl)) {}

    /// A vector (n), as NumPy's and PyTorch's 1-D lists; `device` is "cpu", "gpu", "cuda:1"
    /// (empty: the backend's default).
    Tensor(std::initializer_list<Entry> vector, const std::string &device = "");

    /// A matrix from its rows.
    Tensor(std::initializer_list<std::initializer_list<double>> rows,
           const std::string &device = "");

    /// Row-major `data` of `shape`.
    static Tensor from_data(const std::vector<double> &data, const Shape &shape,
                            const std::string &device = "", DType dtype = DType::float64);

    /// The tensor of zeros of a shape.
    static Tensor zeros(const Shape &shape, const std::string &device = "");

    /// The tensor of ones of a shape.
    static Tensor ones(const Shape &shape, const std::string &device = "");

    /// The identity matrix of size n.
    static Tensor eye(int64_t n, const std::string &device = "");

    // Construction like a tensor: its backend, device and dtype -----------------------------------

    /// Host values of `shape`.
    static Tensor like(const Tensor &like, const std::vector<double> &data, const Shape &shape);

    /// A tensor of the shape that holds a value, in the type and on the device of this one.
    Tensor full_like(const Shape &shape, double value) const;

    /// A tensor of zeros of a shape, in the type and on the device of this one.
    Tensor zeros_like(const Shape &shape) const { return full_like(shape, 0.0); }

    /// A tensor of ones of a shape, in the type and on the device of this one.
    Tensor ones_like(const Shape &shape) const { return full_like(shape, 1.0); }
    /// The identity (n, n).
    Tensor eye_like(int64_t n) const;
    /// 0, 1, ..., n-1 as a 1-D tensor.
    Tensor arange_like(int64_t n) const;
    /// Zeros, ones and the identity of this tensor's own shape ((..., n, n) for the identity).
    Tensor zeros_like() const { return full_like(shape(), 0.0); }

    /// A tensor of ones of the shape of this one.
    Tensor ones_like() const { return full_like(shape(), 1.0); }

    /// The identity matrix of the size of this one.
    Tensor eye_like() const;


    // Access --------------------------------------------------------------------------------------

    /// The implementation of the tensor.
    const Impl &impl() const { return *impl_; }

    /// The pointer to the implementation.
    const Ptr &ptr() const { return impl_; }

    /// Whether the tensor holds data.
    bool defined() const { return impl_ != nullptr; }

    /// The shape of the tensor.
    const Shape &shape() const { return impl_->shape; }

    /// The number of axes.
    int64_t ndim() const { return impl_->shape.size(); }
    /// The size of `axis` (negative counts from the end).
    int64_t size(int axis) const;

    /// The number of entries.
    int64_t numel() const { return impl_->shape.numel(); }

    /// The number type of the entries.
    DType dtype() const { return impl_->dtype; }

    /// The name of the device.
    std::string device() const { return impl_->device.name(); }

    /// The device of the tensor.
    Device device_id() const { return impl_->device; }
    /// The name that the tensor's backend is registered under ("eigen", "lean", "torch", ...).
    const char *backend_name() const;

    /// Whether the operations on this tensor may run in several threads of the library at once
    /// (Backend::allows_threads of its backend).
    bool allows_threads() const;
    /// Whether matmul sums as Eigen's dense kernels do (the Eigen backend), so that a host loop
    /// can reproduce a product bit for bit.
    bool products_as_eigen() const;
    /// Whether the entries are doubles in the memory of the CPU, so that a host algorithm in double
    /// precision reads them unchanged.
    bool holds_host_doubles() const;
    /// Whether the operations are those of the CORALean oracle (the lean backend), the one backend
    /// whose results a certificate covers.
    bool computes_as_lean() const;

    /// The entries as host values, row-major.
    std::vector<double> data() const { return impl_->data(); }
    /// The entry of a tensor of one entry.
    double item() const;


    // Gradients -----------------------------------------------------------------------------------

    /// Whether the tensor takes part in a gradient computation.
    bool requires_grad() const { return impl_->requires_grad(); }

    /// The tensor without its gradient history.
    Tensor detach() const { return Tensor(impl_->detach()); }

    /// The same values; a second derivative through them is Error::not_supported, for a derivative
    /// by hand that autograd takes as a constant.
    Tensor once_differentiable() const { return Tensor(impl_->once_differentiable()); }


    // Device and dtype ----------------------------------------------------------------------------

    /// The same values on `device` ("cpu", "gpu", "cuda:1"), or in another dtype.
    Tensor to(const std::string &device) const;

    /// The tensor in another number type.
    Tensor to(DType dtype) const;


    // Elementwise ---------------------------------------------------------------------------------

    friend Tensor operator+(const Tensor &a, const Tensor &b) { return a.add(b); }
    friend Tensor operator+(Tensor &&a, const Tensor &b) { return std::move(a).add(b); }
    friend Tensor operator-(const Tensor &a, const Tensor &b) { return a.subtract(b); }
    friend Tensor operator-(Tensor &&a, const Tensor &b) { return std::move(a).subtract(b); }
    friend Tensor operator*(const Tensor &a, double s) { return a.scalar_op(Binary::multiply, s); }
    friend Tensor operator*(Tensor &&a, double s) {
        return std::move(a).scalar_op(Binary::multiply, s);
    }
    friend Tensor operator*(double s, const Tensor &a) { return a * s; }
    friend Tensor operator*(double s, Tensor &&a) { return std::move(a) * s; }
    // with a number, on either side
    friend Tensor operator+(const Tensor &a, double s) { return a.scalar_op(Binary::add, s); }
    friend Tensor operator+(double s, const Tensor &a) { return a.scalar_op(Binary::add, s); }
    friend Tensor operator-(const Tensor &a, double s) { return a.scalar_op(Binary::subtract, s); }
    friend Tensor operator-(double s, const Tensor &a) {
        return a.scalar_op(Binary::subtract, s, true);
    }
    friend Tensor operator/(const Tensor &a, double s) { return a.scalar_op(Binary::divide, s); }
    // an operand nobody else holds is written in place
    friend Tensor operator+(Tensor &&a, double s) { return std::move(a).scalar_op(Binary::add, s); }
    friend Tensor operator+(double s, Tensor &&a) { return std::move(a) + s; }
    friend Tensor operator-(Tensor &&a, double s) {
        return std::move(a).scalar_op(Binary::subtract, s);
    }
    friend Tensor operator-(double s, Tensor &&a) {
        return std::move(a).scalar_op(Binary::subtract, s, true);
    }
    friend Tensor operator/(Tensor &&a, double s) {
        return std::move(a).scalar_op(Binary::divide, s);
    }
    friend Tensor operator/(double s, const Tensor &a) {
        return a.scalar_op(Binary::divide, s, true);
    }
    friend Tensor operator-(const Tensor &a) { return a.negative(); }

    // the named forms; an rvalue tensor that alone owns its memory is reused
    Tensor add(const Tensor &o) const & { return binary(Binary::add, o); }

    /// The elementwise sum of the tensor and another tensor or a number.
    Tensor add(const Tensor &o) && { return std::move(*this).binary(Binary::add, o); }

    /// The elementwise difference of the tensor and another tensor or a number.
    Tensor subtract(const Tensor &o) const & { return binary(Binary::subtract, o); }

    /// The elementwise difference of the tensor and another tensor or a number.
    Tensor subtract(const Tensor &o) && { return std::move(*this).binary(Binary::subtract, o); }

    /// The elementwise product of the tensor and another tensor or a number.
    Tensor multiply(const Tensor &o) const & { return binary(Binary::multiply, o); }

    /// The elementwise product of the tensor and another tensor or a number.
    Tensor multiply(const Tensor &o) && { return std::move(*this).binary(Binary::multiply, o); }

    /// The elementwise quotient of the tensor and another tensor or a number.
    Tensor divide(const Tensor &o) const & { return binary(Binary::divide, o); }

    /// The elementwise quotient of the tensor and another tensor or a number.
    Tensor divide(const Tensor &o) && { return std::move(*this).binary(Binary::divide, o); }

    /// The elementwise power of the tensor and another tensor or a number.
    Tensor pow(const Tensor &o) const { return binary(Binary::pow, o); }

    /// The elementwise power of the tensor and another tensor or a number.
    Tensor pow(double p) const { return scalar_op(Binary::pow, p); }

    /// The elementwise maximum of the tensor and another tensor or a number.
    Tensor maximum(const Tensor &o) const { return binary(Binary::maximum, o); }

    /// The elementwise minimum of the tensor and another tensor or a number.
    Tensor minimum(const Tensor &o) const { return binary(Binary::minimum, o); }

    /// The elementwise maximum of the tensor and another tensor or a number.
    Tensor maximum(double s) const & { return scalar_op(Binary::maximum, s); }

    /// The elementwise maximum of the tensor and another tensor or a number.
    Tensor maximum(double s) && { return std::move(*this).scalar_op(Binary::maximum, s); }

    /// The elementwise minimum of the tensor and another tensor or a number.
    Tensor minimum(double s) const & { return scalar_op(Binary::minimum, s); }

    /// The elementwise minimum of the tensor and another tensor or a number.
    Tensor minimum(double s) && { return std::move(*this).scalar_op(Binary::minimum, s); }

    /// The elementwise remainder of the tensor and another tensor or a number.
    Tensor remainder(const Tensor &o) const { return binary(Binary::remainder, o); }

    /// The elementwise two-argument arctangent of the tensor and another tensor or a number.
    Tensor atan2(const Tensor &o) const { return binary(Binary::atan2, o); }

    /// The elementwise equality test of the tensor and another tensor or a number.
    Tensor equal(const Tensor &o) const { return binary(Binary::equal, o); }

    /// The elementwise inequality test of the tensor and another tensor or a number.
    Tensor not_equal(const Tensor &o) const { return binary(Binary::not_equal, o); }


    // Comparisons ---------------------------------------------------------------------------------

    // comparisons: 1 where they hold, else 0
    Tensor less(const Tensor &o) const { return binary(Binary::less, o); }

    /// The elementwise less-or-equal test of the tensor and another tensor or a number.
    Tensor less_equal(const Tensor &o) const { return binary(Binary::less_equal, o); }

    /// The elementwise greater-than test of the tensor and another tensor or a number.
    Tensor greater(const Tensor &o) const { return binary(Binary::greater, o); }

    /// The elementwise greater-or-equal test of the tensor and another tensor or a number.
    Tensor greater_equal(const Tensor &o) const { return binary(Binary::greater_equal, o); }
    /// op(x, s) with a number s; scalar_first gives op(s, x).
    Tensor scalar_op(Binary op, double s, bool scalar_first = false) const &;

    /// The binary operation of the tensor and a number, optionally with the number first.
    Tensor scalar_op(Binary op, double s, bool scalar_first = false) &&;


    // The functions of one operand ----------------------------------------------------------------

    // the functions of one operand
    Tensor negative() const { return unary(Unary::negative); }

    /// The elementwise absolute value of the tensor.
    Tensor abs() const & { return unary(Unary::abs); }

    /// The elementwise absolute value of the tensor.
    Tensor abs() && { return std::move(*this).unary(Unary::abs); }

    /// The elementwise sign of the tensor.
    Tensor sign() const { return unary(Unary::sign); }

    /// The elementwise floor of the tensor.
    Tensor floor() const { return unary(Unary::floor); }

    /// The elementwise ceiling of the tensor.
    Tensor ceil() const { return unary(Unary::ceil); }

    /// The elementwise rounded value of the tensor.
    Tensor round() const { return unary(Unary::round); }

    /// The elementwise square root of the tensor.
    Tensor sqrt() const { return unary(Unary::sqrt); }

    /// The elementwise exponential of the tensor.
    Tensor exp() const { return unary(Unary::exp); }

    /// The elementwise natural logarithm of the tensor.
    Tensor log() const { return unary(Unary::log); }

    /// The elementwise sine of the tensor.
    Tensor sin() const { return unary(Unary::sin); }

    /// The elementwise cosine of the tensor.
    Tensor cos() const { return unary(Unary::cos); }

    /// The elementwise tangent of the tensor.
    Tensor tan() const { return unary(Unary::tan); }

    /// The elementwise arcsine of the tensor.
    Tensor asin() const { return unary(Unary::asin); }

    /// The elementwise arccosine of the tensor.
    Tensor acos() const { return unary(Unary::acos); }

    /// The elementwise arctangent of the tensor.
    Tensor atan() const { return unary(Unary::atan); }

    /// The elementwise hyperbolic sine of the tensor.
    Tensor sinh() const { return unary(Unary::sinh); }

    /// The elementwise hyperbolic cosine of the tensor.
    Tensor cosh() const { return unary(Unary::cosh); }

    /// The elementwise hyperbolic tangent of the tensor.
    Tensor tanh() const { return unary(Unary::tanh); }

    /// The elementwise inverse hyperbolic sine of the tensor.
    Tensor asinh() const { return unary(Unary::asinh); }
    // the inverse hyperbolic functions
    Tensor acosh() const { return unary(Unary::acosh); }

    /// The elementwise inverse hyperbolic tangent of the tensor.
    Tensor atanh() const { return unary(Unary::atanh); }
    // masks: 1 where it holds, else 0
    Tensor isnan() const { return unary(Unary::isnan); }

    /// The elementwise test for infinity of the tensor.
    Tensor isinf() const { return unary(Unary::isinf); }

    /// The elementwise test for finiteness of the tensor.
    Tensor isfinite() const { return unary(Unary::isfinite); }

    /// The elementwise square of the tensor.
    Tensor square() const;

    /// The elementwise logistic sigmoid of the tensor.
    Tensor sigmoid() const;

    /// The entries limited to the range from low to high.
    Tensor clip(double low, double high) const;

    /// a where cond is nonzero, else b; the three broadcast.
    static Tensor where(const Tensor &cond, const Tensor &a, const Tensor &b);

    /// The same functions of a number or of a whole tensor, without `<cmath>`:
    /// `Tensor::cos(0.2)` is a double, so `Tensor A({{Tensor::cos(phi), -Tensor::sin(phi)}, ...})`
    /// builds a rotation matrix; `Tensor::cos(t)` is `t.cos()`.
    static double sin(double x) { return std::sin(x); }

    /// The cosine of a number or of every element of a tensor.
    static double cos(double x) { return std::cos(x); }

    /// The tangent of a number or of every element of a tensor.
    static double tan(double x) { return std::tan(x); }

    /// The exponential of a number or of every element of a tensor.
    static double exp(double x) { return std::exp(x); }

    /// The natural logarithm of a number or of every element of a tensor.
    static double log(double x) { return std::log(x); }

    /// The square root of a number or of every element of a tensor.
    static double sqrt(double x) { return std::sqrt(x); }

    /// The sine of a number or of every element of a tensor.
    static Tensor sin(const Tensor &t) { return t.sin(); }

    /// The cosine of a number or of every element of a tensor.
    static Tensor cos(const Tensor &t) { return t.cos(); }

    /// The tangent of a number or of every element of a tensor.
    static Tensor tan(const Tensor &t) { return t.tan(); }

    /// The exponential of a number or of every element of a tensor.
    static Tensor exp(const Tensor &t) { return t.exp(); }

    /// The natural logarithm of a number or of every element of a tensor.
    static Tensor log(const Tensor &t) { return t.log(); }

    /// The square root of a number or of every element of a tensor.
    static Tensor sqrt(const Tensor &t) { return t.sqrt(); }

    // Reductions along `axis` (negative counts from the end) --------------------------------------

    /// The sum along an axis.
    Tensor sum(int axis, bool keepdims = false) const {
        return reduce(Reduce::sum, axis, keepdims);
    }

    /// The product of the tensor along an axis.
    Tensor prod(int axis, bool keepdims = false) const {
        return reduce(Reduce::prod, axis, keepdims);
    }

    /// The maximum of the tensor along an axis.
    Tensor max(int axis, bool keepdims = false) const {
        return reduce(Reduce::max, axis, keepdims);
    }

    /// The minimum of the tensor along an axis.
    Tensor min(int axis, bool keepdims = false) const {
        return reduce(Reduce::min, axis, keepdims);
    }

    /// The index of the maximum of the tensor along an axis.
    Tensor argmax(int axis, bool keepdims = false) const;

    /// The index of the minimum of the tensor along an axis.
    Tensor argmin(int axis, bool keepdims = false) const;

    /// The cumulative sum of the tensor along an axis.
    Tensor cumsum(int axis) const;

    /// The mean of the tensor along an axis.
    Tensor mean(int axis, bool keepdims = false) const;

    /// The any-test of the tensor along an axis.
    Tensor any(int axis, bool keepdims = false) const;

    /// The all-test of the tensor along an axis.
    Tensor all(int axis, bool keepdims = false) const;

    /// The count of the nonzero entries of the tensor along an axis.
    Tensor count_nonzero(int axis, bool keepdims = false) const;

    /// The softmax along an axis.
    Tensor softmax(int axis) const;
    /// Over all entries, as a (1, 1) tensor.
    Tensor sum() const;

    /// The maximum of all elements.
    Tensor max() const;

    /// The minimum of all elements.
    Tensor min() const;


    // Shape and selection -------------------------------------------------------------------------

    /// The tensor of another shape with the same entries.
    Tensor reshape(const Shape &shape) const;

    /// The tensor with its axes permuted.
    Tensor permute_dims(const std::vector<int> &axes) const;

    /// The tensor broadcast to a shape.
    Tensor broadcast_to(const Shape &shape) const;
    /// x[..., start:stop:step, ...] along `axis`; stop is clamped to the size.
    Tensor slice(int axis, int64_t start, int64_t stop, int64_t step = 1) const;
    /// The entries at `idx` along `axis`: a 1-D tensor of indices like this one, or host indices.
    Tensor take(const Tensor &idx, int axis) const;

    /// The slices at the indices along an axis.
    Tensor take(const std::vector<int64_t> &idx, int axis) const;

    /// The slices at the indices along an axis.
    Tensor take(std::initializer_list<int64_t> idx, int axis) const {
        return take(std::vector<int64_t>(idx), axis);
    }

    /// The entries picked along an axis by an index tensor.
    Tensor take_along_axis(const Tensor &idx, int axis) const;

    /// The tensors joined along an axis.
    static Tensor concat(const std::vector<Tensor> &parts, int axis);

    /// The tensors joined along an axis.
    static Tensor concat(std::initializer_list<Tensor> parts, int axis);
    /// Tensors of one shape along a new axis (0: a new leading batch axis).
    static Tensor stack(const std::vector<Tensor> &parts, int axis = 0);

    /// The tensor with its last two axes swapped.
    Tensor matrix_transpose() const;

    /// The tensor with a new axis of size 1.
    Tensor expand_dims(int axis) const;

    /// The tensor without an axis of size 1.
    Tensor squeeze(int axis) const;

    /// The tensor reversed along an axis.
    Tensor flip(int axis) const;

    /// The tensor repeated the given number of times along each axis.
    Tensor tile(const std::vector<int64_t> &reps) const;
    /// A column (..., n, 1) as the diagonal matrix (..., n, n).
    Tensor diag() const;
    /// The diagonal of (..., n, m) as a column (..., min(n, m), 1).
    Tensor diagonal() const;

    /// The lower triangle from the k-th diagonal.
    Tensor tril(int64_t k = 0) const;

    /// The upper triangle from the k-th diagonal.
    Tensor triu(int64_t k = 0) const;

    /// The block diagonal matrix of the blocks.
    static Tensor block_diag(const std::vector<Tensor> &blocks);


    // Sorting -------------------------------------------------------------------------------------

    /// The indices that sort the tensor along an axis.
    Tensor argsort(int axis = -1, bool descending = false) const;

    /// The tensor sorted along an axis.
    Tensor sort(int axis = -1, bool descending = false) const;
    /// The k largest (or smallest) along `axis` in order, and their indices; ties by index.
    std::pair<Tensor, Tensor> topk(int64_t k, int axis = -1, bool largest = true) const;
    /// The flat (row-major) indices of the nonzero entries, on the host.
    std::vector<int64_t> nonzero() const;

    // Linear algebra, batched over the leading axes -----------------------------------------------

    /// The matrix product with another tensor.
    Tensor matmul(const Tensor &o) const;
    /// x with A x = B.
    Tensor solve(const Tensor &B) const;

    /// The inverse of a matrix.
    Tensor inv() const;
    /// The least-squares x of A x = B, for A of full column rank.
    Tensor lstsq(const Tensor &B) const;

    /// The pseudo-inverse of a matrix.
    Tensor pinv() const;
    /// The number of singular values above tol (negative: max(n, m) eps times the largest).
    int64_t matrix_rank(double tol = -1) const;

    /// The Cholesky factor of a symmetric positive definite matrix.
    Tensor cholesky() const;
    /// Q (..., n, k) and R (..., k, m), k = min(n, m), with diag(R) >= 0.
    std::pair<Tensor, Tensor> qr() const;
    /// U, S (a column, descending) and V with A = U diag(S) V^T; each column of U has its
    /// entry of largest magnitude positive.
    std::array<Tensor, 3> svd() const;
    /// The eigenvalues (an ascending column) and eigenvectors of a symmetric matrix; each vector
    /// has its entry of largest magnitude positive.
    std::pair<Tensor, Tensor> eigh() const;

    /// The trace of a matrix.
    Tensor trace() const;

    /// The Kronecker product with another tensor.
    Tensor kron(const Tensor &o) const;

    /// The matrix exponential.
    Tensor expm() const;
    /// The convolution (cross-correlation) of (N, C, H, W) with the kernel (O, C / groups, kh,
    /// kw): (N, O, Ho, Wo), Ho = (H + top + bottom - dilation (kh - 1) - 1) / stride + 1.
    Tensor conv2d(const Tensor &kernel, const ConvSpec &spec = ConvSpec()) const;
    /// The transpose of that convolution (its adjoint): (N, O, Ho, Wo) back to (N, C, H, W) for the
    /// convolution's input `size` (H, W).
    Tensor conv_transpose2d(const Tensor &kernel, const std::array<int64_t, 2> &size,
                            const ConvSpec &spec = ConvSpec()) const;
    /// The 1, 2, inf or Frobenius norm of (..., n, m), as (..., 1, 1).
    Tensor matrix_norm(Norm ord = Norm::fro) const;
    /// The 1, 2 or inf norm along `axis`.
    Tensor vector_norm(Norm ord, int axis, bool keepdims = false) const;


    // Fused primitives ----------------------------------------------------------------------------

    /// M c and M G, the linear map of the zonotope of the center c (..., n) and the generators G
    /// (..., m, n), one per row: c M' and G M' for M (..., k, n).
    static std::pair<Tensor, Tensor> zonotope_linear_map(const Tensor &M, const Tensor &c,
                                                         const Tensor &G);
    /// The map of (c, G) (as above) by the interval matrix [inf, sup]: T c and the rows
    /// [G T'; diag(R (|c| + sum|G|))], T = (inf + sup) / 2, R the larger of |inf - T|, |sup - T|.
    static std::pair<Tensor, Tensor> zonotope_interval_map(const Tensor &inf, const Tensor &sup,
                                                           const Tensor &c, const Tensor &G);
    /// The linear combination of (c1, G1) and (c2, G2) of one shape (centers (..., n), generators
    /// (..., m, n)): (c1 + c2) / 2 and the rows [(G1 + G2) / 2; (G1 - G2) / 2; (c1 - c2) / 2].
    static std::pair<Tensor, Tensor> zonotope_linear_combination(const Tensor &c1, const Tensor &G1,
                                                                 const Tensor &c2,
                                                                 const Tensor &G2);
    /// The bounds of I M, I = [inf, sup] an interval matrix: each entry the sum over k of the
    /// smaller and the larger of inf_ik m_kj and sup_ik m_kj.
    static std::pair<Tensor, Tensor> interval_matmul(const Tensor &inf, const Tensor &sup,
                                                     const Tensor &M);
    /// The bounds of M I: interval_matmul with the point matrix on the left.
    static std::pair<Tensor, Tensor> matmul_interval(const Tensor &M, const Tensor &inf,
                                                     const Tensor &sup);
    /// The rows of G (..., m, n) by Girard's score sum|g| - max|g|, largest first and stable:
    /// the indices (..., keep, 1) of the first `keep` and (..., m - keep, 1) of the rest.
    std::pair<Tensor, Tensor> girard_split(int64_t keep) const;
    /// sum(|x|) along the last axis, kept: (..., n, m) -> (..., n, 1).
    Tensor abs_sum() const;
    /// sum(|x|) over the rows of each matrix, as a column: (..., m, n) -> (..., n, 1); the radius
    /// of a zonotope of generator rows.
    Tensor abs_sum_rows() const;

  private:
    Tensor binary(Binary op, const Tensor &o) const &;
    Tensor binary(Binary op, const Tensor &o) &&;
    Tensor unary(Unary op) const &;
    Tensor unary(Unary op) &&;
    Tensor reduce(Reduce op, int axis, bool keepdims) const;
    /// The Impl to change in place, if this tensor is its only owner.
    Impl *unique();

    Ptr impl_;
};

/// The ids of the built-in backends, which the registry hands out first, in this order; other code
/// asks a tensor for its backend_name(). Id 2 stays reserved for torch without libtorch.
namespace backend_id {
/// The id of the Eigen backend.
inline constexpr uint8_t eigen = 0;
/// The id of the lean backend.
inline constexpr uint8_t lean = 1;
/// The id of the torch backend.
inline constexpr uint8_t torch = 2;
} // namespace backend_id


// Backend Selection -------------------------------------------------------------------------------

/// The backend `backend`, name[:device][,option]...: "eigen", "lean", "torch", "torch:cuda:1,tf32",
/// or any name that register_backend registered. The same string gives the same backend object.
const Tensor::Backend &backend(const std::string &backend);

/// This thread's backend for new tensors: its innermost BackendScope, else the process default.
const Tensor::Backend &backend();

/// The backend on which new tensors are made, for every thread without a BackendScope: initially
/// $CORACPP_BACKEND, else Eigen (libtorch only when chosen). Certificates come with "lean" only.
void set_default_backend(const std::string &backend);

/// Makes new tensors on the backend `backend` on this thread until the scope ends; existing
/// tensors keep their own. Certificates come with the backend "lean" only.
class BackendScope {
  public:
    /// Selects the backend by its name for the scope.
    explicit BackendScope(const std::string &backend);

    /// Restores the backend that was set before.
    ~BackendScope();

    /// A scope cannot be copied.
    BackendScope(const BackendScope &) = delete;

    /// A scope cannot be assigned.
    BackendScope &operator=(const BackendScope &) = delete;

  private:
    const Tensor::Backend *previous_;
};

/// The text of a Tensor (its shape, then its values row by row); operator<< writes it.
std::ostream &tensor_print(std::ostream &out, const Tensor &t);

/// Prints the tensor.
std::ostream &operator<<(std::ostream &out, const Tensor &t);

} // namespace cora

namespace cora::tensor {
/// cora::Tensor is also cora::tensor::Tensor, as cora.Tensor is cora.tensor.Tensor in Python.
using cora::Tensor;
} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
