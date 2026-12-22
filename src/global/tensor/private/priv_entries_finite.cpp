// priv_entries_finite - whether no entry of the tensors is NaN or infinite
//
// The entries of a CPU tensor are read in place, without an allocation. On another device it is one
// sum per tensor and one read of their total; only a total that is not finite looks at the entries,
// as large finite ones can overflow in it. No gradient is recorded.
//
// Syntax:
//           bool ok = priv_entries_finite(tensors);
//
// Inputs:
//           tensors - the tensors, each of any shape (...); undefined ones are skipped
//
// Outputs:
//           ok - whether every entry is finite
//
// See also: priv_check_finite.h

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls isfinite on arrays in the memory of the CPU

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_entries_finite.h"
#include "cora/global/backend/host.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the n entries are finite: a finite sum has only finite entries. The sum runs in lanes,
/// which the compiler vectorizes without changing the order within one.
template <class T>
bool aux_finite(const void *data, int64_t n) {
    constexpr int64_t kLanes = 16;
    const T *x = static_cast<const T *>(data);
    // 1. the sum of every lane, then of the lanes and the rest
    std::array<T, kLanes> lanes{};
    int64_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        for (int64_t k = 0; k < kLanes; ++k) {
            lanes[std::size_t(k)] += x[i + k];
        }
    }
    T sum = 0;
    for (const T lane : lanes) {
        sum += lane;
    }
    for (; i < n; ++i) {
        sum += x[i];
    }
    // 2. large finite entries can overflow in the sum: the entries decide
    return std::isfinite(sum) || std::all_of(x, x + n, [](T v) { return std::isfinite(v); });
}

/// Whether every entry of a tensor in the memory of the CPU is finite.
bool aux_host_finite(const Tensor &t) {
    const void *data = host_data(t);
    return t.dtype() == DType::float32 ? aux_finite<float>(data, t.numel())
                                       : aux_finite<double>(data, t.numel());
}

/// Whether every entry of a tensor on any device is finite, computed there.
bool aux_device_finite(const Tensor &t) {
    return t.numel() == 0 || t.detach().isfinite().min().item() == 1.0;
}

/// Whether every entry of the tensors on another device is finite, by one read of their total.
bool aux_devices_finite(std::span<const Tensor> tensors) {
    Tensor total;
    for (const Tensor &t : tensors) {
        if (t.defined() && !is_host(t)) {
            const Tensor sum = t.detach().sum();
            total = total.defined() ? total + sum : sum;
        }
    }
    if (!total.defined() || std::isfinite(total.item())) {
        return true;
    }
    // large finite entries can overflow in the sum: the entries decide
    return std::all_of(tensors.begin(), tensors.end(), [](const Tensor &t) {
        return !t.defined() || is_host(t) || aux_device_finite(t);
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_entries_finite(std::span<const Tensor> tensors) {
    // 1. the tensors in the memory of the CPU, read in place
    const bool host = std::all_of(tensors.begin(), tensors.end(), [](const Tensor &t) {
        return !t.defined() || !is_host(t) || aux_host_finite(t);
    });
    // 2. and those on another device
    return host && aux_devices_finite(tensors);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
