// lean - the lean backend of Tensor: float64 tensors with the arithmetic of the CORALean oracle
//
// The backend runs an algorithm of CORA.cpp with the arithmetic that the CORALean oracle uses at
// dtype "nearest": IEEE binary64, round-to-nearest, no fused multiply-add, and the sums of
// CORALean's `sumUp`, which nests to the right, `f 0 + (f 1 + (... + (f (n-1) + 0)))`. Its tensors
// are the reference HostTensors (host_tensor.h) with every operation as defined there, the derived
// and fused ones as their portable defaults: the result of an operation then equals the oracle's
// bit for bit. It is a reference, not a fast backend.

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the backends of Tensor replace MATLAB's matrices.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/lean.h"
#include "cora/global/error.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"
#include "global/backend/host_tensor.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Makes lean tensors: float64 on the CPU only.
struct LeanBackend : Tensor::Backend {
    LeanBackend() : Backend(backend_id::lean, "lean") {}
    Tensor::Ptr make(const std::vector<double> &data, const Shape &shape, const std::string &device,
                     DType dtype) const override {
        if (!device.empty() && device != "cpu") {
            CORA_FAIL(Error::wrong_value, "the lean backend runs on the CPU only");
        }
        if (dtype != DType::float64) {
            CORA_FAIL(Error::not_supported, "the lean backend computes in float64 only");
        }
        auto t = host::HostTensor<double>::make(shape, backend_id::lean);
        std::copy(data.begin(), data.end(), t->p);
        return t;
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

// Backend -----------------------------------------------------------------------------------------

std::shared_ptr<Tensor::Backend> lean_backend(const BackendSpec &spec) {
    if (!spec.device.empty() || !spec.options.empty()) {
        CORA_FAIL(Error::wrong_value, "the lean backend has no device or options: use 'lean'");
    }
    return std::make_shared<LeanBackend>();
}

BackendDoc lean_doc() {
    return {"the certified reference: float64 on the CPU, in the order of the CORALean oracle; "
            "certificates hold up to rounding errors",
            {"cpu"},
            {}};
}

bool is_lean(const Tensor &t) { return t.impl().backend == backend_id::lean; }

bool certifies(const Tensor &t) { return is_lean(t); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
