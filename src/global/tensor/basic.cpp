// basic - the small functions of Tensor: accessors, shape queries and the one-line delegations
//
// Besides the members of Tensor and its Impl, the file holds dtype_name and set_default_backend.
// Each calls one other function (the backend, a derived operation or a reshape) and adds no
// algorithm of its own. The default expm (Higham's scaling and squaring) and matrix_norm of a
// backend are the derived ones; eigen and libtorch override them. sum, min
// and max without an axis reduce the flattened tensor, as a (1, 1) tensor. to takes "cpu" (or the
// empty string), "gpu" or "cuda" for CUDA device 0, "cuda:<index>" or a device that a backend made;
// an unknown name raises Error::wrong_value, and eigen and lean run on the CPU only.
// set_default_backend is atomic, so threads may call it; initially $CORACPP_BACKEND, else "eigen".
//
// See also: tensor

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_backend_registry.h"
#include "global/tensor/private/priv_check_expm_norm.h"
#include "global/tensor/private/priv_default.h"
#include "global/tensor/private/priv_device_types.h"
#include "global/tensor/private/priv_text.h"

#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ====================================  aux_too_many_axes  =================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   13-December-2026
// Reviewed:      ---

/// Raises the error that a shape has more than kMaxRank axes.
void Shape::aux_too_many_axes() {
    // the message names the shape, which the user's call made
    const detail::NamedCall call("Shape");
    CORA_FAIL(Error::not_supported, "at most " + std::to_string(kMaxRank) + " axes are supported");
}


// ==========================================  name  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

/// The name of the device: "cpu", "cuda:0", "npu" (index 0) or "npu:1".
std::string Device::name() const {
    if (type == Type::cpu) {
        return "cpu";
    }
    if (type == Type::cuda) {
        return "cuda:" + std::to_string(index);
    }
    return priv_device_type_name(type) + (index == 0 ? "" : ":" + std::to_string(index));
}


// ===================================  set_backend_threads  ================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Sets the number of threads of the backend, where it has any.
void detail::set_backend_threads([[maybe_unused]] int n) {
#ifdef CORACPP_TORCH
    torch_set_threads(n);
#endif
}


// ========================================  full_like  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// A tensor of the shape that holds a value, in the type and on the device of this one.
Tensor Tensor::full_like(const Shape &shape, double value) const {
    return Tensor(impl_->full(shape, value));
}


// =======================================  arange_like  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// 0, 1, ..., n-1 as a 1-D tensor.
Tensor Tensor::arange_like(int64_t n) const { return Tensor(impl_->arange(n)); }


// ==========================================  size  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The size of `axis` (negative counts from the end).
int64_t Tensor::size(int axis) const { return impl_->shape[detail::axis_of(axis, ndim())]; }


// ======================================  backend_name  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

/// The name that the tensor's backend is registered under ("eigen", "lean", "torch", ...).
const char *Tensor::backend_name() const { return backend_name_of(impl_->backend); }


// =====================================  allows_threads  ===================================== //
// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

/// Whether the operations on this tensor may run in several threads of the library at once.
bool Tensor::allows_threads() const { return priv_backend_threads(impl_->backend); }


// ====================================  products_as_eigen  =================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Whether matmul sums as Eigen's dense kernels do (the Eigen backend), so that a host loop can
/// reproduce a product bit for bit.
bool Tensor::products_as_eigen() const { return impl_->backend == backend_id::eigen; }


// ===================================  holds_host_doubles  =================================== //
// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

/// Whether the entries are doubles in the memory of the CPU, read unchanged by a host algorithm.
bool Tensor::holds_host_doubles() const {
    return impl_->dtype == DType::float64 && device() == "cpu";
}


// ====================================  computes_as_lean  ==================================== //
// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

/// Whether the operations are those of the CORALean oracle (the lean backend).
bool Tensor::computes_as_lean() const { return impl_->backend == backend_id::lean; }


// ===========================================  to  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The same values on `device` ("cpu", "gpu", "cuda:1"), or in another dtype.
Tensor Tensor::to(DType dtype) const { return Tensor(impl_->to(dtype)); }


// =========================================  unique  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The implementation of the tensor for a change in place if it is not shared, else null.
Tensor::Impl *Tensor::unique() {
    return impl_ && impl_.use_count() == 1 ? const_cast<Impl *>(impl_.get()) : nullptr;
}


// ========================================  scalar_op  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// op(x, s) with a number s; scalar_first gives op(s, x).
Tensor Tensor::scalar_op(Binary op, double s, bool scalar_first) const & {
    return Tensor(impl_->scalar(op, s, scalar_first));
}


// ==========================================  unary  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// isnan, isinf and isfinite produce masks, without gradient as the comparisons.
Tensor Tensor::unary(Unary op) const & { return Tensor(impl_->unary(op)); }


// =========================================  argmax  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The index of the maximum of the tensor along an axis.
Tensor Tensor::argmax(int axis, bool keepdims) const {
    return reduce(Reduce::argmax, axis, keepdims);
}


// =========================================  argmin  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The index of the minimum of the tensor along an axis.
Tensor Tensor::argmin(int axis, bool keepdims) const {
    return reduce(Reduce::argmin, axis, keepdims);
}


// =========================================  reshape  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// A view where the backend can (the host backends always), else a copy.
Tensor Tensor::reshape(const Shape &s) const {
    if (s.numel() != numel()) {
        CORA_FAIL(Error::dimension_mismatch,
                  priv_text(shape()) + " cannot hold the shape " + priv_text(s));
    }
    return Tensor(impl_->reshape(s));
}


// ======================================  broadcast_to  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// The checks of the selections: axes in range, indices on the tensor's own backend.
Tensor Tensor::broadcast_to(const Shape &s) const { return Tensor(impl_->broadcast_to(s)); }


// ========================================  cholesky  ======================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The Cholesky factor of a symmetric positive definite matrix.
Tensor Tensor::cholesky() const { return Tensor(impl_->cholesky()); }


// ==========================================  expm  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   13-December-2026
// Reviewed:      ---

/// The matrix exponential.
Tensor Tensor::expm() const {
    // 1. the messages of the backend's expm name this call
    const detail::NamedCall call("Tensor.expm");
    priv_check_expm_norm(*this);
    // 2. the backend's matrix exponential
    return Tensor(impl_->expm());
}


// =======================================  matrix_norm  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// The norms as ops.def defines them.
Tensor Tensor::matrix_norm(Norm ord) const { return Tensor(impl_->matrix_norm(ord)); }


// =========================================  square  ========================================= //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

/// The elementwise square of the tensor.
Tensor Tensor::square() const { return multiply(*this); }


// ==========================================  clip  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

/// The entries limited to the range from low to high.
Tensor Tensor::clip(double low, double high) const { return maximum(low).minimum(high); }


// ==========================================  mean  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

/// The mean of the tensor along an axis.
Tensor Tensor::mean(int axis, bool keepdims) const {
    return sum(axis, keepdims) / static_cast<double>(size(axis));
}


// ======================================  count_nonzero  ===================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

/// The count of the nonzero entries of the tensor along an axis.
Tensor Tensor::count_nonzero(int axis, bool keepdims) const {
    const Tensor x = detail::without_gradient(TensorOp::count_nonzero, *this);
    return x.scalar_op(Binary::not_equal, 0.0).sum(axis, keepdims);
}


// =======================================  expand_dims  ====================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// Views through reshape.
Tensor Tensor::expand_dims(int axis) const {
    const int a = detail::axis_of(axis, ndim() + 1);
    Shape s;
    for (int d = 0; d <= ndim(); ++d) {
        s.push_back(d == a ? 1 : shape()[d < a ? d : d - 1]);
    }
    return reshape(s);
}


// ==========================================  trace  ========================================= //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

/// The trace of a matrix.
Tensor Tensor::trace() const { return diagonal().sum(-2, true); }


// =========================================  cumsum  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// The running sum along the axis, done by the backend.
Tensor Tensor::cumsum(int axis) const {
    // 1. the backend sums along the axis
    return Tensor(impl_->cumsum(detail::axis_of(axis, ndim())));
}


// =======================================  dtype_name  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// The name of a number type: "float64" or "float32".
const char *dtype_name(DType dtype) { return dtype == DType::float32 ? "float32" : "float64"; }


// =======================================  Impl::expm  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// The default of the backend's matrix exponential: Higham's scaling and squaring (derived::expm).
Tensor::Ptr Tensor::Impl::expm() const { return derived::expm(Tensor(self())).ptr(); }


// ===========================================  inv  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// The inverse solves A X = I, so its sums and failures are those of solve.
Tensor Tensor::inv() const { return solve(eye_like(size(-1))); }


// ====================================  Impl::matrix_norm  =================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// The default of the backend's matrix norm: derived::matrix_norm.
Tensor::Ptr Tensor::Impl::matrix_norm(Tensor::Norm ord) const {
    // 1. the norm from the derived operations
    return derived::matrix_norm(Tensor(self()), ord).ptr();
}


// ===========================================  max  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// The largest of all entries, as a (1, 1) tensor.
Tensor Tensor::max() const { return reshape({numel()}).max(0).reshape({1, 1}); }


// ===========================================  min  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// The smallest of all entries, as a (1, 1) tensor.
Tensor Tensor::min() const { return reshape({numel()}).min(0).reshape({1, 1}); }


// ===================================  set_default_backend  ================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// The backend on which new tensors are made, for every thread without a BackendScope.
void set_default_backend(const std::string &backend) {
    // 1. the backend becomes the default of new tensors
    priv_default().store(&cora::backend(backend), std::memory_order_release);
}


// ===========================================  sum  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// The sum of all entries, as a (1, 1) tensor.
Tensor Tensor::sum() const { return reshape({numel()}).sum(0).reshape({1, 1}); }


// =======================================  to (device)  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// The same tensor on the device of the name.
Tensor Tensor::to(const std::string &device) const {
    // 1. the device of the name, which the backend moves the entries to
    return Tensor(impl_->to(parse_device(device)));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
