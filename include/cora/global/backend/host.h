// host - the CPU memory of eigen and lean tensors, shared without a copy
//
// A host tensor can borrow memory it does not own (a numpy array): it keeps the owner alive and
// never writes to it. Its own memory can be lent out the same way (a numpy array over a result):
// the view holds the pointer v.data, the element type v.dtype, the shape v.shape and the owner
// v.keep.
//
// Syntax:
//           Tensor t = host_borrow(ptr, DType::float64, {n, m}, owner, backend_id::eigen);
//           HostView v = host_view(t);
//
// See also: eigen.h, lean.h, src/global/python/convert.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <memory>

namespace cora {

/// Whether the tensor lives on the host backends (eigen or lean).
bool is_host(const Tensor &t);

/// A host tensor of the backend `backend` (backend_id::eigen or lean) over row-major `data`;
/// `owner` keeps the memory alive. No copy.
Tensor host_borrow(const void *data, DType dtype, const Shape &shape,
                   const std::shared_ptr<const void> &owner, uint8_t backend);

/// The memory of a host tensor: row-major entries, and what keeps them alive.
struct HostView {
    /// The first element of the host memory.
    const void *data;
    /// The element type.
    DType dtype;
    /// The shape of the tensor.
    Shape shape;
    /// Keeps the memory alive while the view is in use.
    std::shared_ptr<const void> keep;
    /// Whether nobody else holds the memory, so a receiver may write to it.
    bool unique;
};

/// The view of the host memory of a tensor, without a copy.
HostView host_view(const Tensor &t);

/// The row-major data of a host tensor without a copy of its shape or a reference to the tensor,
/// valid as long as the tensor is.
const void *host_data(const Tensor &t);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
