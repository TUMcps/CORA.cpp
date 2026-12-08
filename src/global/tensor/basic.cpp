// basic - the small functions of Tensor: accessors and shape queries
//
// See also: tensor

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_backend_registry.h"
#include "global/tensor/private/priv_device_types.h"
#include "global/tensor/private/priv_text.h"

#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ====================================  aux_too_many_axes  =================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Raises the error that a shape has more than kMaxRank axes.
void Shape::aux_too_many_axes() {
    CORA_FAIL(Error::not_supported,
              "CoraTensor: at most " + std::to_string(kMaxRank) + " axes are supported");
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
int64_t Tensor::size(int axis) const { return impl_->shape[detail::axis_of(axis, ndim(), "size")]; }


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
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::reshape: " + priv_text(shape()) +
                                                 " cannot hold the shape " + priv_text(s));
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
// Last update:   23-November-2026
// Reviewed:      ---

/// The matrix exponential.
Tensor Tensor::expm() const { return Tensor(impl_->expm()); }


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
    const int a = detail::axis_of(axis, ndim() + 1, "expand_dims");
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

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
