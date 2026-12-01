// tensor - the constructors of Tensor
//
// Every operation checks that its operands share backend, device and dtype and then calls the
// backend. An rvalue operand that alone owns its memory is reused in place (copy-on-write). The
// derived operations are in derived.cpp, the fused ones in fused.cpp, the table in ops.cpp.
//
// Syntax:
//           BackendScope scope("torch");   Tensor t({{1, 2}, {3, 4}});   Tensor z = t.zeros_like();
//
// See also: tensor.h, derived.cpp, eigen.cpp, torch.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: Tensor replaces MATLAB's matrices.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/error.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_batch_with.h"
#include "global/tensor/private/priv_default.h"
#include "global/tensor/private/priv_require_matrix.h"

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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The parts joined along `axis`: checked to share one place and rank, passed on without a heap
/// copy of the list when it is short.
template <class It>
Tensor aux_concat(It first, It last, int axis) {
    const std::size_t count = static_cast<std::size_t>(last - first);
    if (count == 0) CORA_FAIL(Error::wrong_value, "CoraTensor::concat: no tensors given");
    const Tensor &head = *first;
    const int a = detail::axis_of(axis, head.ndim(), "concat");
    if (count == 1) return head;
    constexpr std::size_t kShort = 16;
    const Tensor::Impl *small[kShort];
    std::vector<const Tensor::Impl *> large;
    if (count > kShort) large.resize(count);
    const Tensor::Impl **impls = count > kShort ? large.data() : small;
    std::size_t i = 0;
    for (It it = first; it != last; ++it, ++i) {
        detail::check_pair(head, *it, "concat");
        if (it->ndim() != head.ndim())
            CORA_FAIL(Error::dimension_mismatch, "CoraTensor::concat: the parts differ in rank");
        impls[i] = &it->impl();
    }
    // the backend concatenates the parts after the rank and pair checks
    return Tensor(head.impl().concat({impls, count}, a));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The backend scope -------------------------------------------------------------------------------

BackendScope::BackendScope(const std::string &spec) : previous_(priv_scoped) {
    priv_scoped = &backend(spec);
}

BackendScope::~BackendScope() { priv_scoped = previous_; }


// Constructors ------------------------------------------------------------------------------------

// A column from a list of numbers.
Tensor::Tensor(std::initializer_list<Entry> vector, const std::string &device) {
    std::vector<double> data;
    for (const Entry &e : vector) data.push_back(e.value);
    *this = from_data(data, {static_cast<int64_t>(data.size())}, device);
}

// A matrix from a list of rows, which must all be as long as the first.
Tensor::Tensor(std::initializer_list<std::initializer_list<double>> rows,
               const std::string &device) {
    std::vector<double> data;
    for (const auto &row : rows) {
        if (row.size() != rows.begin()->size())
            CORA_FAIL(Error::wrong_value, "CoraTensor: the rows of a matrix differ in length");
        data.insert(data.end(), row.begin(), row.end());
    }
    // the rows joined into one array of the first row's length
    *this = from_data(
        data, {static_cast<int64_t>(rows.size()), static_cast<int64_t>(rows.begin()->size())},
        device);
}


// Named constructors ------------------------------------------------------------------------------

// Host data of a shape, on the current backend.
Tensor Tensor::from_data(const std::vector<double> &data, const Shape &shape,
                         const std::string &device, DType dtype) {
    if (static_cast<int64_t>(data.size()) != shape.numel())
        CORA_FAIL(Error::wrong_value, "CoraTensor: the data does not fill the shape");
    return Tensor(backend().make(data, shape, device, dtype));
}

Tensor Tensor::zeros(const Shape &shape, const std::string &device) {
    return from_data(std::vector<double>(static_cast<std::size_t>(shape.numel()), 0.0), shape,
                     device);
}

Tensor Tensor::ones(const Shape &shape, const std::string &device) {
    return from_data(std::vector<double>(static_cast<std::size_t>(shape.numel()), 1.0), shape,
                     device);
}

Tensor Tensor::eye(int64_t n, const std::string &device) { return zeros({1}, device).eye_like(n); }

Tensor Tensor::like(const Tensor &like, const std::vector<double> &data, const Shape &shape) {
    if (static_cast<int64_t>(data.size()) != shape.numel())
        CORA_FAIL(Error::wrong_value, "CoraTensor: the data does not fill the shape");
    return Tensor(like.impl().like(data.data(), shape));
}

// the selection and the joins, which are named constructors of a batch of tensors
Tensor Tensor::where(const Tensor &cond, const Tensor &a, const Tensor &b) {
    detail::check_pair(cond, a, "where");
    detail::check_pair(cond, b, "where");
    return Tensor(cond.detach().impl().where(*a.impl_, *b.impl_));
}

// One part is itself.
Tensor Tensor::concat(const std::vector<Tensor> &parts, int axis) {
    return aux_concat(parts.begin(), parts.end(), axis);
}

Tensor Tensor::concat(std::initializer_list<Tensor> parts, int axis) {
    return aux_concat(parts.begin(), parts.end(), axis);
}

// Each part with a new axis of size 1, joined along it.
Tensor Tensor::stack(const std::vector<Tensor> &parts, int axis) {
    if (parts.empty()) CORA_FAIL(Error::wrong_value, "CoraTensor::stack: no tensors given");
    std::vector<Tensor> lifted;
    for (const Tensor &p : parts) {
        if (p.shape() != parts[0].shape())
            CORA_FAIL(Error::dimension_mismatch, "CoraTensor::stack: the tensors differ in shape");
        lifted.push_back(p.expand_dims(axis));
    }
    return concat(lifted, axis);
}

// Each block's rows padded with zeros left and right, the rows stacked.
Tensor Tensor::block_diag(const std::vector<Tensor> &blocks) {
    if (blocks.empty()) CORA_FAIL(Error::wrong_value, "CoraTensor::block_diag: no blocks given");
    int64_t total = 0;
    for (const Tensor &b : blocks) {
        priv_require_matrix(b, "block_diag");
        total += b.size(-1);
    }
    std::vector<Tensor> rows;
    int64_t before = 0;
    for (const Tensor &b : blocks) {
        const int64_t n = b.size(-2), m = b.size(-1);
        std::vector<Tensor> parts;
        if (before > 0) parts.push_back(b.zeros_like(priv_batch_with(b, 2, {n, before})));
        parts.push_back(b);
        if (total - before - m > 0)
            parts.push_back(b.zeros_like(priv_batch_with(b, 2, {n, total - before - m})));
        rows.push_back(concat(parts, -1));
        before += m;
    }
    // each row holds one block between zeros; the rows are stacked along the rows axis
    return concat(rows, -2);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
