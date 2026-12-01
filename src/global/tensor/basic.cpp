// basic - the small functions of Tensor: accessors and shape queries
//
// See also: tensor

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_backend_name.h"
#include "global/tensor/private/priv_text.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

// ====================================  aux_too_many_axes  =================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

void Shape::aux_too_many_axes() {
    CORA_FAIL(Error::not_supported,
              "CoraTensor: at most " + std::to_string(kMaxRank) + " axes are supported");
}


// ==========================================  name  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

std::string Device::name() const {
    return type == Type::cpu ? "cpu" : "cuda:" + std::to_string(index);
}


// ===================================  set_backend_threads  ================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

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

Tensor Tensor::full_like(const Shape &shape, double value) const {
    return Tensor(impl_->full(shape, value));
}


// =======================================  arange_like  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

Tensor Tensor::arange_like(int64_t n) const { return Tensor(impl_->arange(n)); }


// ==========================================  size  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

int64_t Tensor::size(int axis) const { return impl_->shape[detail::axis_of(axis, ndim(), "size")]; }


// ======================================  backend_name  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

const char *Tensor::backend_name() const { return priv_backend_name(impl_->backend); }


// ====================================  products_as_eigen  =================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

bool Tensor::products_as_eigen() const { return impl_->backend == backend_id::eigen; }


// ===========================================  to  =========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

Tensor Tensor::to(DType dtype) const { return Tensor(impl_->to(dtype)); }


// =========================================  unique  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

Tensor::Impl *Tensor::unique() {
    return impl_ && impl_.use_count() == 1 ? const_cast<Impl *>(impl_.get()) : nullptr;
}


// ========================================  scalar_op  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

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

Tensor Tensor::argmax(int axis, bool keepdims) const {
    return reduce(Reduce::argmax, axis, keepdims);
}


// =========================================  argmin  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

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
    if (s.numel() != numel())
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::reshape: " + priv_text(shape()) +
                                                 " cannot hold the shape " + priv_text(s));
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

Tensor Tensor::cholesky() const { return Tensor(impl_->cholesky()); }


// ==========================================  expm  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

Tensor Tensor::expm() const { return Tensor(impl_->expm()); }


// =======================================  matrix_norm  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// The norms as ops.def defines them.
Tensor Tensor::matrix_norm(Norm ord) const { return Tensor(impl_->matrix_norm(ord)); }


// =========================================  square  ========================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

Tensor Tensor::square() const { return multiply(*this); }


// ==========================================  clip  ========================================== //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

Tensor Tensor::clip(double low, double high) const { return maximum(low).minimum(high); }


// ==========================================  mean  ========================================== //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

Tensor Tensor::mean(int axis, bool keepdims) const {
    return sum(axis, keepdims) / static_cast<double>(size(axis));
}


// ======================================  count_nonzero  ===================================== //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

Tensor Tensor::count_nonzero(int axis, bool keepdims) const {
    const Tensor x = detail::without_gradient(TensorOp::count_nonzero, *this);
    return x.scalar_op(Binary::not_equal, 0.0).sum(axis, keepdims);
}


// =======================================  expand_dims  ====================================== //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// Views through reshape.
Tensor Tensor::expand_dims(int axis) const {
    const int a = detail::axis_of(axis, ndim() + 1, "expand_dims");
    Shape s;
    for (int d = 0; d <= ndim(); ++d) s.push_back(d == a ? 1 : shape()[d < a ? d : d - 1]);
    return reshape(s);
}


// ==========================================  trace  ========================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

Tensor Tensor::trace() const { return diagonal().sum(-2, true); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
