// toy_backend - a small Tensor backend for the tests of the backend registry
//
// The backend implements only the core operations of Tensor::Impl, each by the lean backend's, and
// leaves every derived and fused operation to its portable default. It has a device type of its
// own, "toy": a tensor on "toy:1" is kept there, never taken for the CPU. The tests register it
// by name and run the tests that every backend must pass on it; a backend author starts from
// this file (docs/backend.md).
//
// Syntax:
//           id = test::register_toy_backend(name);
//           id = test::register_toy_backend(name, seen);
//           id = test::register_toy_backend(name, seen, replace);
//
// Inputs:
//           name - the name to register the backend under
//           seen - where the factory writes the last spec that it was asked for; optional, default:
//             nowhere
//           replace - whether a taken name is replaced; optional, default: false
//
// Outputs:
//           id - the id of the registration
//
// See also: test_tensor_backend_registry.cpp, backend_registry.h

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace test {

using cora::Device;
using cora::DType;
using cora::Shape;
using cora::Tensor;
using Binary = Tensor::Binary;
using Reduce = Tensor::Reduce;
using Unary = Tensor::Unary;

/// A tensor of the toy backend: a lean tensor, on the CPU or on a toy device.
struct ToyTensor : Tensor::Impl {
    /// The lean tensor that does the work.
    Ptr inner;

    /// Wraps a lean tensor on `device` under the id of the toy backend.
    ToyTensor(Ptr inner, Device device, uint8_t id)
        : Tensor::Impl(inner->shape, inner->dtype, device, id), inner(std::move(inner)) {}

    /// The lean tensor of an operand, which Tensor has checked to be a toy tensor.
    static const Impl &of(const Impl &o) { return *static_cast<const ToyTensor &>(o).inner; }

    /// The result of the lean operation, on this tensor's device.
    Ptr wrap(Ptr r) const { return std::make_shared<ToyTensor>(std::move(r), device, backend); }

    // construction and access
    std::vector<double> data() const override { return inner->data(); }
    Ptr to(Device target) const override {
        if (target.type != Device::Type::cpu && target.type != cora::device_type("toy")) {
            CORA_FAIL(cora::Error::wrong_value,
                      "the toy backend has the devices cpu and toy, not " + target.name());
        }
        return std::make_shared<ToyTensor>(inner, target, backend);
    }
    Ptr to(DType target) const override { return wrap(inner->to(target)); }
    Ptr like(const double *values, const Shape &s) const override {
        return wrap(inner->like(values, s));
    }
    Ptr full(const Shape &s, double value) const override { return wrap(inner->full(s, value)); }
    Ptr arange(int64_t n) const override { return wrap(inner->arange(n)); }
    // elementwise
    Ptr binary(Binary op, const Impl &o) const override { return wrap(inner->binary(op, of(o))); }
    Ptr scalar(Binary op, double s, bool first) const override {
        return wrap(inner->scalar(op, s, first));
    }
    Ptr unary(Unary op) const override { return wrap(inner->unary(op)); }
    Ptr where(const Impl &a, const Impl &b) const override {
        return wrap(inner->where(of(a), of(b)));
    }
    // reductions
    Ptr reduce(Reduce op, int axis, bool keepdims) const override {
        return wrap(inner->reduce(op, axis, keepdims));
    }
    Ptr cumsum(int axis) const override { return wrap(inner->cumsum(axis)); }
    // shape and selection
    Ptr reshape(const Shape &s) const override { return wrap(inner->reshape(s)); }
    Ptr permute_dims(const std::vector<int> &axes) const override {
        return wrap(inner->permute_dims(axes));
    }
    Ptr broadcast_to(const Shape &s) const override { return wrap(inner->broadcast_to(s)); }
    Ptr slice(int axis, int64_t start, int64_t stop, int64_t step) const override {
        return wrap(inner->slice(axis, start, stop, step));
    }
    Ptr take(const Impl &idx, int axis) const override { return wrap(inner->take(of(idx), axis)); }
    Ptr take_along_axis(const Impl &idx, int axis) const override {
        return wrap(inner->take_along_axis(of(idx), axis));
    }
    Ptr concat(std::span<const Impl *const> parts, int axis) const override {
        std::vector<const Impl *> lean;
        for (const Impl *p : parts) {
            lean.push_back(&of(*p));
        }
        return wrap(inner->concat(lean, axis));
    }
    Ptr argsort(int axis, bool descending) const override {
        return wrap(inner->argsort(axis, descending));
    }
    // linear algebra
    Ptr matmul(const Impl &o) const override { return wrap(inner->matmul(of(o))); }
    Ptr solve(const Impl &b) const override { return wrap(inner->solve(of(b))); }
    Ptr cholesky() const override { return wrap(inner->cholesky()); }
    std::pair<Ptr, Ptr> qr() const override {
        auto [q, r] = inner->qr();
        return {wrap(q), wrap(r)};
    }
    std::array<Ptr, 3> svd() const override {
        auto [u, s, v] = inner->svd();
        return {wrap(u), wrap(s), wrap(v)};
    }
    std::pair<Ptr, Ptr> eigh() const override {
        auto [w, v] = inner->eigh();
        return {wrap(w), wrap(v)};
    }
};

/// Makes toy tensors from host numbers, on the CPU or a toy device.
struct ToyBackend : Tensor::Backend {
    /// The id of the registration.
    uint8_t toy_id;

    /// A backend that tags its tensors with `id`.
    explicit ToyBackend(uint8_t id) : toy_id(id) {}

    uint8_t id() const override { return toy_id; }
    std::string name() const override { return "toy"; }
    Tensor::Ptr make(const std::vector<double> &data, const Shape &shape, const std::string &device,
                     DType dtype) const override {
        const Device where = cora::parse_device(device);
        return std::make_shared<ToyTensor>(cora::backend("lean").make(data, shape, "", dtype),
                                           where, toy_id);
    }
};

/// Registers the toy backend as `name`, and its device type "toy"; the factory writes the spec it
/// is asked for to `seen` if given, and raises Error::wrong_value for an option.
inline uint8_t register_toy_backend(const std::string &name, cora::BackendSpec *seen = nullptr,
                                    bool replace = false) {
    cora::device_type("toy");
    const cora::BackendFactory factory = [seen](const cora::BackendSpec &spec) {
        if (seen) {
            *seen = spec;
        }
        if (!spec.options.empty()) {
            CORA_FAIL(cora::Error::wrong_value, "the toy backend has no options");
        }
        return std::make_shared<ToyBackend>(spec.id);
    };
    return cora::register_backend(
        name, factory,
        {"a test backend: lean arithmetic behind the core operations", {"cpu", "toy"}, {}},
        replace);
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
