// torch - the libtorch backend of Tensor: batched float64 or float32 tensors on the CPU or a GPU
//
// TorchTensor implements the operations of Tensor::Impl on torch::Tensor, so autograd
// differentiates through them; TorchBackend makes tensors from host numbers. Masks and indices
// are tensors of the operand's dtype, as on the other backends.

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the backends of Tensor replace MATLAB's matrices.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"

#include <ATen/ScalarOps.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <limits>
#include <mutex>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Binary = Tensor::Binary;
using Unary = Tensor::Unary;
using Reduce = Tensor::Reduce;
using Norm = Tensor::Norm;

constexpr double kInf = std::numeric_limits<double>::infinity();


// Matrix Exponential ------------------------------------------------------------------------------

/// `value`, which is `e^A`, with a hand-written backward pass: the gradient of `<G, e^A>` with
/// respect to `A` is the upper-right block of `exp([[Aᵀ, G], [0, Aᵀ]])`, so nothing is stored per
/// Taylor term or squaring.
struct ExpmFunction : torch::autograd::Function<ExpmFunction> {
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx, const torch::Tensor &a,
                                 const torch::Tensor &value) {
        ctx->save_for_backward({a});
        return value.detach().clone();
    }

    static torch::autograd::tensor_list backward(torch::autograd::AutogradContext *ctx,
                                                 torch::autograd::tensor_list grad) {
        const torch::Tensor a = ctx->get_saved_variables()[0];
        const int64_t n = a.size(-1);
        const torch::Tensor at = a.transpose(-2, -1);
        const torch::Tensor top = torch::cat({at, grad[0]}, -1);
        const torch::Tensor bottom = torch::cat({torch::zeros_like(at), at}, -1);
        const torch::Tensor big = torch::matrix_exp(torch::cat({top, bottom}, -2));
        return {big.narrow(-2, 0, n).narrow(-1, n, n), torch::Tensor()};
    }
};


// One Derivative Only -----------------------------------------------------------------------------

/// The gradient g of a function of x as it is, whose own backward pass (a second derivative, in g
/// or in x) is refused.
struct RefuseFunction : torch::autograd::Function<RefuseFunction> {
    static torch::Tensor forward(torch::autograd::AutogradContext *, const torch::Tensor &g,
                                 const torch::Tensor &) {
        return g.clone();
    }

    static torch::autograd::tensor_list backward(torch::autograd::AutogradContext *,
                                                 const torch::autograd::tensor_list &) {
        CORA_FAIL(Error::not_supported, "a second derivative through a derivative by hand, which "
                                        "is differentiable once");
    }
};

/// The identity, whose gradient a second derivative (create_graph) must not pass.
struct OnceFunction : torch::autograd::Function<OnceFunction> {
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx, const torch::Tensor &x) {
        ctx->save_for_backward({x});
        return x.clone();
    }

    static torch::autograd::tensor_list backward(torch::autograd::AutogradContext *ctx,
                                                 const torch::autograd::tensor_list &grad) {
        // without create_graph the gradient has no graph
        if (!grad[0].defined() || !torch::GradMode::is_enabled()) {
            return grad;
        }
        return {RefuseFunction::apply(grad[0], ctx->get_saved_variables()[0])};
    }
};


// Tensor ------------------------------------------------------------------------------------------

DType aux_dtype(const torch::Tensor &t) {
    return t.scalar_type() == torch::kFloat ? DType::float32 : DType::float64;
}

torch::ScalarType aux_scalar(DType d) {
    return d == DType::float32 ? torch::kFloat : torch::kDouble;
}

/// The Device of a libtorch device: the CPU, CUDA, or a device type of its own ("meta", "mps"),
/// which is kept and never taken for the CPU.
Device aux_device(const torch::Device &d) {
    if (d.is_cpu()) {
        return {};
    }
    const auto index = static_cast<int8_t>(d.has_index() ? d.index() : 0);
    if (d.is_cuda()) {
        return {Device::Type::cuda, index};
    }
    return {device_type(c10::DeviceTypeName(d.type(), true)), index};
}

/// Whether float32 is cast to float64 and back on the device: a host cast of a large buffer is a
/// threaded loop, slow on a busy machine, but another device ("mps") may have no float64.
bool aux_casts(const torch::Device &d) { return d.is_cpu() || d.is_cuda(); }

/// A copy of a host buffer of doubles on a device in a dtype.
torch::Tensor aux_upload(const torch::Tensor &host, const torch::Device &device,
                         torch::ScalarType dtype) {
    return aux_casts(device) ? host.to(device, torch::kDouble, false, true).to(dtype)
                             : host.to(dtype).to(device, dtype, false, true);
}

/// A floating tensor: float64 and float32 stay, anything else becomes float64.
torch::Tensor aux_floating(const torch::Tensor &t) {
    return t.scalar_type() == torch::kDouble || t.scalar_type() == torch::kFloat
               ? t
               : t.to(torch::kDouble);
}

/// A torch::Tensor; custom_backward selects the hand-written backward pass of expm and is passed on
/// to every tensor made from this one.
struct TorchTensor : Tensor::Impl {
    torch::Tensor t;
    bool custom_backward;
    TorchTensor(torch::Tensor x, bool custom)
        : Tensor::Impl(Shape(x.sizes().vec()), aux_dtype(x), aux_device(x.device()),
                       backend_id::torch),
          t(std::move(x)), custom_backward(custom) {}

    Ptr wrap(const torch::Tensor &r) const {
        return std::make_shared<TorchTensor>(aux_floating(r), custom_backward);
    }
    static const torch::Tensor &of(const Impl &o) { return static_cast<const TorchTensor &>(o).t; }
    /// A mask or index result in this tensor's dtype.
    Ptr values(const torch::Tensor &r) const { return wrap(r.to(t.scalar_type())); }

    // Construction and access
    std::vector<double> data() const override {
        const torch::Tensor own = aux_casts(t.device()) ? t.detach() : t.detach().cpu();
        const torch::Tensor host = own.to(torch::kDouble).cpu().contiguous();
        return std::vector<double>(host.data_ptr<double>(), host.data_ptr<double>() + host.numel());
    }
    Ptr to(Device d) const override {
        if (d.type == Device::Type::cpu) {
            return wrap(t.to(torch::Device(torch::kCPU)));
        }
        if (d.type == Device::Type::cuda) {
            return wrap(t.to(torch::Device(torch::kCUDA, d.index)));
        }
        return wrap(t.to(torch_device(d.name())));
    }
    Ptr to(DType d) const override { return wrap(t.to(aux_scalar(d))); }
    Ptr like(const double *v, const Shape &s) const override {
        const torch::Tensor host =
            torch::from_blob(const_cast<double *>(v), std::vector<int64_t>(s), torch::kDouble);
        return wrap(aux_upload(host, t.device(), t.scalar_type()));
    }
    Ptr full(const Shape &s, double value) const override {
        return wrap(torch::full(std::vector<int64_t>(s), value, t.options().requires_grad(false)));
    }
    Ptr arange(int64_t n) const override {
        return wrap(torch::arange(n, t.options().requires_grad(false)));
    }
    // the gradient flag is the one of the tensor
    bool requires_grad() const override { return t.requires_grad(); }
    Ptr detach() const override { return t.requires_grad() ? wrap(t.detach()) : self(); }
    Ptr once_differentiable() const override {
        return t.requires_grad() ? wrap(OnceFunction::apply(t)) : self();
    }

    // Elementwise
    static torch::Tensor apply(Binary op, const torch::Tensor &a, const torch::Tensor &b) {
        switch (op) {
        case Binary::add:
            return a + b;
        case Binary::subtract:
            return a - b;
        case Binary::multiply:
            return a * b;
        case Binary::divide:
            return a / b;
        case Binary::pow:
            return torch::pow(a, b);
        // the extrema, the remainder and atan2
        case Binary::maximum:
            return torch::maximum(a, b);
        case Binary::minimum:
            return torch::minimum(a, b);
        case Binary::remainder:
            return torch::remainder(a, b);
        case Binary::atan2:
            return torch::atan2(a, b);
        // the comparisons give 1 or 0 of the operand type
        case Binary::equal:
            return torch::eq(a, b).to(a.scalar_type());
        case Binary::not_equal:
            return torch::ne(a, b).to(a.scalar_type());
        case Binary::less:
            return torch::lt(a, b).to(a.scalar_type());
        case Binary::less_equal:
            return torch::le(a, b).to(a.scalar_type());
        case Binary::greater:
            return torch::gt(a, b).to(a.scalar_type());
        case Binary::greater_equal:
            return torch::ge(a, b).to(a.scalar_type());
        }
        CORA_FAIL(Error::wrong_value, "unknown elementwise operation");
    }
    Ptr binary(Binary op, const Impl &o) const override { return wrap(apply(op, t, of(o))); }
    // the operations whose values and type do not depend on the form of the number
    static bool exact_with_scalar(Binary op) {
        return op == Binary::add || op == Binary::subtract || op == Binary::multiply ||
               op == Binary::maximum || op == Binary::minimum;
    }
    Ptr scalar(Binary op, double s, bool scalar_first) const override {
        // on a GPU an exact operation of float32 or float64 takes the number as a host scalar
        const bool host = t.is_cuda() && exact_with_scalar(op) &&
                          (t.scalar_type() == torch::kDouble || t.scalar_type() == torch::kFloat);
        const torch::Tensor v = host ? at::native::wrapped_scalar_tensor(s)
                                     : torch::scalar_tensor(s, t.options().requires_grad(false));
        return wrap(scalar_first ? apply(op, v, t) : apply(op, t, v));
    }
    // round halves away from zero (MATLAB), torch.round to even; a zero is +0, as CORALean's
    static torch::Tensor round(const torch::Tensor &x) {
        const torch::Tensor whole = torch::trunc(x);
        const torch::Tensor tie = (x - whole).abs() == 0.5;
        return torch::where(tie, whole + torch::sign(x), torch::round(x)) + 0.0;
    }
    Ptr unary(Unary op) const override {
        switch (op) {
        case Unary::negative:
            return wrap(-t);
        case Unary::abs:
            return wrap(t.abs());
        case Unary::sign:
            return wrap(t.sign());
        case Unary::floor:
            return wrap(t.floor());
        case Unary::ceil:
            return wrap(t.ceil());
        case Unary::round:
            return wrap(round(t));
        case Unary::sqrt:
            // the remaining elementwise functions, one case each
            return wrap(t.sqrt());
        case Unary::exp:
            return wrap(t.exp());
        case Unary::log:
            return wrap(t.log());
        // the functions of torch, within the ulp bounds of ops.def of the C library's
        case Unary::sin:
            return wrap(t.sin());
        case Unary::cos:
            return wrap(t.cos());
        case Unary::tan:
            return wrap(t.tan());
        case Unary::asin:
            return wrap(t.asin());
        case Unary::acos:
            return wrap(t.acos());
        case Unary::atan:
            return wrap(t.atan());
        // the hyperbolic functions, then the tests
        case Unary::sinh:
            return wrap(t.sinh());
        case Unary::cosh:
            return wrap(t.cosh());
        case Unary::tanh:
            return wrap(t.tanh());
        case Unary::asinh:
            return wrap(t.asinh());
        case Unary::acosh:
            return wrap(t.acosh());
        case Unary::atanh:
            return wrap(t.atanh());
        case Unary::isnan:
            return values(t.isnan());
        case Unary::isinf:
            return values(t.isinf());
        case Unary::isfinite:
            return values(t.isfinite());
        }
        // an unknown function is refused
        CORA_FAIL(Error::wrong_value, "unknown elementwise function");
    }
    Ptr where(const Impl &a, const Impl &b) const override {
        return wrap(torch::where(t != 0, of(a), of(b)));
    }

    // Reductions
    Ptr reduce(Reduce op, int axis, bool keepdims) const override {
        switch (op) {
        case Reduce::sum:
            return wrap(t.sum(axis, keepdims));
        case Reduce::prod:
            return wrap(t.prod(axis, keepdims));
        case Reduce::max:
            return wrap(std::get<0>(t.max(axis, keepdims)));
        case Reduce::min:
            return wrap(std::get<0>(t.min(axis, keepdims)));
        case Reduce::argmax:
            return values(t.argmax(axis, keepdims));
        case Reduce::argmin:
            return values(t.argmin(axis, keepdims));
        }
        CORA_FAIL(Error::wrong_value, "the reduction is not one of the known ones");
    }
    Ptr cumsum(int axis) const override { return wrap(t.cumsum(axis)); }

    // Shape and selection
    Ptr reshape(const Shape &s) const override { return wrap(t.reshape(std::vector<int64_t>(s))); }
    Ptr permute_dims(const std::vector<int> &axes) const override {
        return wrap(t.permute(std::vector<int64_t>(axes.begin(), axes.end())));
    }
    Ptr broadcast_to(const Shape &s) const override {
        return wrap(t.expand(std::vector<int64_t>(s)));
    }
    Ptr slice(int axis, int64_t start, int64_t stop, int64_t step) const override {
        return wrap(t.slice(axis, start, stop, step));
    }
    Ptr take(const Impl &idx, int axis) const override {
        return wrap(t.index_select(axis, of(idx).to(torch::kLong)));
    }
    Ptr take_along_axis(const Impl &idx, int axis) const override {
        return wrap(torch::take_along_dim(t, of(idx).to(torch::kLong), axis));
    }
    Ptr concat(std::span<const Impl *const> parts, int axis) const override {
        std::vector<torch::Tensor> all;
        for (const Impl *r : parts) {
            all.push_back(of(*r));
        }
        // torch::cat takes the parts as a list of tensors
        return wrap(torch::cat(all, axis));
    }
    Ptr argsort(int axis, bool descending) const override {
        return values(torch::argsort(t, /*stable=*/true, axis, descending));
    }

    // Linear algebra
    Ptr matmul(const Impl &o) const override { return wrap(t.matmul(of(o))); }
    Ptr solve(const Impl &b) const override {
        // torch reads a right-hand side one short of t as a batch of vectors: wrong if shapes agree
        const torch::Tensor &rhs = of(b);
        auto [x, info] =
            torch::linalg_solve_ex(t, rhs.dim() + 1 == t.dim() ? rhs.unsqueeze(0) : rhs);
        // a singular matrix gives NaN, as Eigen's LU does, instead of an exception of torch
        const torch::Tensor singular = info.gt(0).unsqueeze(-1).unsqueeze(-1);
        return wrap(torch::where(singular, torch::full_like(x, std::nan("")), x));
    }
    Ptr cholesky() const override { return wrap(torch::linalg_cholesky(t)); }
    std::pair<Ptr, Ptr> qr() const override {
        const auto [Q, R] = torch::linalg_qr(t, "reduced");
        return {wrap(Q), wrap(R)};
    }
    std::array<Ptr, 3> svd() const override {
        const auto [U, S, Vh] = torch::linalg_svd(t, /*full_matrices=*/false);
        return {wrap(U), wrap(S.unsqueeze(-1)), wrap(Vh.transpose(-2, -1))};
    }
    std::pair<Ptr, Ptr> eigh() const override {
        const auto [w, V] = torch::linalg_eigh(t);
        return {wrap(w.unsqueeze(-1)), wrap(V)};
    }

    // Native versions of derived operations
    Ptr expm() const override {
        return custom_backward && t.requires_grad()
                   ? expm_value(wrap(torch::matrix_exp(t.detach())))
                   : wrap(torch::matrix_exp(t));
    }
    Ptr expm_value(const Ptr &value) const override {
        return custom_backward && t.requires_grad() ? wrap(ExpmFunction::apply(t, of(*value)))
                                                    : value;
    }
    Ptr sort(int axis, bool descending) const override {
        return wrap(std::get<0>(torch::sort(t, /*stable=*/true, axis, descending)));
    }
    Ptr diag() const override { return wrap(torch::diag_embed(t.squeeze(-1))); }
    Ptr conv2d(const Impl &kernel, const TensorConvSpec &spec) const override {
        // torch pads both sides alike: other padding by zeros around the input first
        const bool even = spec.pads[0] == spec.pads[2] && spec.pads[1] == spec.pads[3];
        const torch::Tensor x =
            even ? t
                 : torch::constant_pad_nd(
                       t, {spec.pads[1], spec.pads[3], spec.pads[0], spec.pads[2]}, 0.0);
        const std::vector<int64_t> pad{even ? spec.pads[0] : 0, even ? spec.pads[1] : 0};
        return wrap(torch::conv2d(x, of(kernel), {}, {spec.stride[0], spec.stride[1]}, pad,
                                  {spec.dilation[0], spec.dilation[1]}, spec.groups));
    }
    Ptr conv_transpose2d(const Impl &kernel, const std::array<int64_t, 2> &size,
                         const TensorConvSpec &spec) const override {
        // the transpose onto the padded input, of which the convolution's input is a window
        const torch::Tensor full =
            torch::conv_transpose2d(t, of(kernel), {}, {spec.stride[0], spec.stride[1]}, {0, 0},
                                    {0, 0}, spec.groups, {spec.dilation[0], spec.dilation[1]});
        // rows and columns of the padded input that no patch reads: zeros after the last one
        const int64_t more_h = std::max<int64_t>(0, spec.pads[0] + size[0] - full.size(2));
        const int64_t more_w = std::max<int64_t>(0, spec.pads[1] + size[1] - full.size(3));
        const torch::Tensor whole =
            more_h + more_w > 0 ? torch::constant_pad_nd(full, {0, more_w, 0, more_h}, 0.0) : full;
        return wrap(whole.slice(2, spec.pads[0], spec.pads[0] + size[0])
                        .slice(3, spec.pads[1], spec.pads[1] + size[1])
                        .contiguous());
    }
    Ptr matrix_norm(Norm ord) const override {
        const std::vector<int64_t> dims = {-2, -1};
        if (ord == Norm::fro) {
            return wrap(torch::linalg_matrix_norm(t, "fro", dims, true));
        }
        const double p = ord == Norm::one ? 1.0 : ord == Norm::two ? 2.0 : kInf;
        return wrap(torch::linalg_matrix_norm(t, p, dims, true));
    }
    Ptr vector_norm(Norm ord, int axis, bool keepdims) const override {
        const double p = ord == Norm::one ? 1.0 : ord == Norm::inf ? kInf : 2.0;
        return wrap(torch::linalg_vector_norm(t, p, std::vector<int64_t>{axis}, keepdims));
    }

    // Fused: CORA's sums of the smaller and larger products, by two products with M+ and M-
    std::pair<Ptr, Ptr> interval_matmul(const Impl &sup, const Impl &M) const override {
        const torch::Tensor mp = of(M).clamp_min(0), mn = of(M).clamp_max(0);
        return {wrap(t.matmul(mp) + of(sup).matmul(mn)), wrap(of(sup).matmul(mp) + t.matmul(mn))};
    }
    std::pair<Ptr, Ptr> matmul_interval(const Impl &inf, const Impl &sup) const override {
        const torch::Tensor mp = t.clamp_min(0), mn = t.clamp_max(0);
        return {wrap(mp.matmul(of(inf)) + mn.matmul(of(sup))),
                wrap(mp.matmul(of(sup)) + mn.matmul(of(inf)))};
    }
};


// Backend -----------------------------------------------------------------------------------------

/// Makes libtorch tensors on one default device.
struct TorchBackend : Tensor::Backend {
    torch::Device device;
    bool custom_backward;
    TorchBackend(torch::Device d, bool custom)
        : Backend(backend_id::torch, "torch"), device(d), custom_backward(custom) {}

    std::string default_device() const override { return device.str(); }
    Tensor::Ptr make(const std::vector<double> &data, const Shape &shape, const std::string &where,
                     DType dtype) const override {
        const torch::Tensor host = torch::from_blob(const_cast<double *>(data.data()),
                                                    std::vector<int64_t>(shape), torch::kDouble);
        const torch::Device target = where.empty() ? device : torch_device(where);
        return std::make_shared<TorchTensor>(aux_upload(host, target, aux_scalar(dtype)),
                                             custom_backward);
    }
};


// Precision ---------------------------------------------------------------------------------------

/// TensorFloat-32 in libtorch's float32 products and convolutions on CUDA (process-wide).
void aux_set_tf32(bool on) {
    at::globalContext().setAllowTF32CuBLAS(on);
    at::globalContext().setAllowTF32CuDNN(on);
}

/// Off at CORA.cpp's first use of libtorch, through a backend or a wrapped tensor alike.
void aux_tf32_default() {
    static std::once_flag once;
    std::call_once(once, [] { aux_set_tf32(false); });
}

/// The options custom_backward and tf32 of a torch spec; another option raises Error::wrong_value.
std::pair<bool, bool> aux_options(const std::vector<std::string> &options) {
    bool custom_backward = false, tf32 = false;
    for (const std::string &one : options) {
        if (one == "custom_backward") {
            custom_backward = true;
        } else if (one == "tf32") {
            tf32 = true;
        } else {
            CORA_FAIL(Error::wrong_value, "unknown backend option '" + one +
                                              "'; the options are custom_backward and tf32");
        }
    }
    return {custom_backward, tf32};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Conversion --------------------------------------------------------------------------------------

std::shared_ptr<Tensor::Backend> torch_backend(const torch::Device &device, bool custom_backward,
                                               bool tf32) {
    configure_threads(); // libtorch's pools, before any work
    // float32 on CUDA in full precision unless asked: an attack's point must hold in ONNX Runtime
    aux_tf32_default();
    aux_set_tf32(tf32);
    return std::make_shared<TorchBackend>(device, custom_backward);
}

// The backend of a spec "torch[:device][,option]...": the device, cpu by default, and the options.
std::shared_ptr<Tensor::Backend> torch_backend(const BackendSpec &spec) {
    const auto [custom_backward, tf32] = aux_options(spec.options);
    return torch_backend(torch_device(spec.device.empty() ? "cpu" : spec.device), custom_backward,
                         tf32);
}

// What the torch backend says about itself in the list of backends.
BackendDoc torch_doc() {
    return {"libtorch: batched, autograd, CUDA; not certified (use lean)",
            {"cpu", "cuda", "cuda:<i>"},
            {"custom_backward", "tf32"}};
}

// Whether libtorch allows TensorFloat-32 in float32 products on CUDA.
bool torch_tf32() { return at::globalContext().allowTF32CuBLAS(); }

Tensor from_torch(const torch::Tensor &t, bool custom_backward) {
    aux_tf32_default();
    return Tensor(std::make_shared<TorchTensor>(aux_floating(t), custom_backward));
}

torch::Tensor to_torch(const Tensor &t) {
    if (!is_torch(t)) {
        CORA_FAIL(Error::wrong_value, "not a tensor of the torch backend");
    }
    return static_cast<const TorchTensor &>(t.impl()).t;
}

void torch_set_threads(int n) {
    at::set_num_threads(n);
    static const bool inter_op = [n] {
        try {
            at::set_num_interop_threads(n);
            return true;
        } catch (const c10::Error &) { // the host program has used the pool already
            return false;
        }
    }();
    (void)inter_op;
}

torch::Device torch_device(const std::string &name) {
    if (name == "gpu") {
        return torch::Device("cuda");
    }
    if (name == "cpu" || name == "cuda" || name.rfind("cuda:", 0) == 0) {
        return torch::Device(name);
    }
    // another device type that libtorch has ("meta", "mps", "xpu"): kept with its own type
    try {
        return torch::Device(name);
    } catch (const c10::Error &) {
        CORA_FAIL(Error::wrong_value,
                  "unknown device '" + name +
                      "'; use cpu, gpu, cuda, cuda:<index> or a device type of libtorch");
    }
}

bool is_torch(const Tensor &t) { return t.impl().backend == backend_id::torch; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
