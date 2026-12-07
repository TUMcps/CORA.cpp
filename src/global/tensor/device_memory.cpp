// device_memory - a device's free memory, its allocator's peak and its cache
//
// Syntax:
//           const DeviceMemory m = device_memory(x.device_id());
//           free_device_cache(device);
//
// See also: global/tensor/device_memory.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA runs on MATLAB's memory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/device_memory.h"
#include "cora/global/tensor/tensor.h"

#ifdef CORACPP_TORCH
#include <ATen/DeviceAccelerator.h>

#include <cstdint>
#endif

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

#ifdef CORACPP_TORCH
/// Whether libtorch's accelerator is CUDA and `device` one of its devices.
bool aux_cuda(Device device) {
    if (device.type != Device::Type::cuda) {
        return false;
    }
    const auto accelerator = at::accelerator::getAccelerator(false);
    return accelerator.has_value() && *accelerator == c10::DeviceType::CUDA;
}

/// The allocator's counts of the CUDA device and the driver's free memory (the allocator's cache is
/// free to it).
DeviceMemory aux_cuda_memory(Device device) {
    DeviceMemory m;
    const auto stats = at::accelerator::getDeviceStats(device.index);
    const auto [driver_free, total] = at::accelerator::getMemoryInfo(device.index);
    (void)total;
    const auto &reserved = stats.reserved_bytes[0], &allocated = stats.allocated_bytes[0];
    m.allocated = allocated.current;
    m.peak = allocated.peak;
    m.free = static_cast<int64_t>(driver_free) + (reserved.current - allocated.current);
    return m;
}
#endif

} // namespace


// ===========================================  MAIN  =========================================== //

// The memory --------------------------------------------------------------------------------------

DeviceMemory device_memory([[maybe_unused]] Device device) {
    // 1. no memory without a CUDA device
    DeviceMemory m;
#ifdef CORACPP_TORCH
    // 2. the memory of the CUDA device
    if (aux_cuda(device)) {
        m = aux_cuda_memory(device);
    }
#endif
    // 3. result
    return m;
}


// The cache ---------------------------------------------------------------------------------------

void free_device_cache([[maybe_unused]] Device device) {
#ifdef CORACPP_TORCH
    // 1. the allocator's cache is free to the driver
    if (aux_cuda(device)) {
        at::accelerator::emptyCache();
    }
#endif
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
