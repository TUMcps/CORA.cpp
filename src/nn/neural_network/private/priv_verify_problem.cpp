// priv_verify_problem - an instance prepared once for verify's strategies, and its confirm check
//
// The network goes to the search dtype and to float64 (on the device of the options). The search
// intervals are the float32 intervals inside the property's (the smallest float32 >= lo, the
// largest <= hi; nearest where that is empty), so that a point of them passes the input check in
// float32 and in float64; the bounds take the float64 intervals that also hold the nearest float32
// of each bound, since the scoring compares a float32 input with the bound rounded to float32. The
// loss of a point is negative inside the unsafe set; a candidate with a loss at most zero goes
// through the confirm check (the objective of the attacks: priv_verify_attacks.cpp).
//
// Syntax:
//           NnProblem problem(nn, property, options, confirm);
//           Tensor l = problem.loss(y, cases);
//
// See also: verify.cpp, priv_verify.h, priv_verify_attacks.cpp
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes the tensors of one interval as arguments
// CORA.cpp: coracpp/neuralNetwork/verify_problem

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kBudget = int64_t{1} << 30; // 1 GiB per batch, unless the options say


// The network and the intervals -------------------------------------------------------------------

/// The search dtype of the options, by default float32 and float64 for a net on the lean backend.
DType aux_search_dtype(const NnVerifyOptions &options, const NeuralNetwork &net) {
    if (options.dtype) {
        return *options.dtype;
    }
    // NOLINTNEXTLINE(backend): lean has no float32
    return net.pairs().layers[0].b.computes_as_lean() ? DType::float64 : DType::float32;
}

/// The first part of the network or the options whose rounding has no formula (empty: none).
std::string aux_no_formula(const NnVerifyOptions &options, const NeuralNetwork &net) {
    // the built-in boundings, without the check's dual bound
    if (options.bounding_method != "zonotope" && options.bounding_method != "conzonotope" &&
        options.bounding_method != "zonotope-alpha") {
        return "the bounding " + options.bounding_method;
    }
    if (options.dual_certificate) {
        return "the option dual_certificate";
    }
    // the activations, and a product's planes
    for (const Activation a : net.pairs().activations) {
        if (a == Activation::product && options.crown_product_steps > 0) {
            return "the option crown_product_steps";
        }
        if (a != Activation::identity && a != Activation::relu && a != Activation::product) {
            return "an activation other than the ReLU and the product";
        }
    }
    return "";
}

/// Whether the bounds round outward, "on" or "off": "auto" is on for a net on the lean backend, if
/// every step has a formula; else `why` is what has none, and "on" is refused.
std::string aux_outward(const NnVerifyOptions &options, const NeuralNetwork &net,
                        std::string &why) {
    // NOLINTNEXTLINE(backend): certificates come from lean
    const bool lean = net.pairs().layers[0].b.computes_as_lean();
    if (options.outward_rounding == "off" || (options.outward_rounding == "auto" && !lean)) {
        return "off";
    }
    // asked for: only where every step has a formula
    const std::string missing = aux_no_formula(options, net);
    if (missing.empty()) {
        return "on";
    }
    if (options.outward_rounding == "on") {
        CORA_FAIL(Error::not_supported, "outward rounding has no formula for " + missing);
    }
    why = "no formula for " + missing;
    return "off";
}

/// The network with its weights in the dtype, on the device (empty: where they are).
std::shared_ptr<const NeuralNetwork> aux_network(const NeuralNetwork &net, DType dtype,
                                                 const std::string &device, bool native) {
    std::vector<Layer> layers;
    for (const Layer &layer : net.pairs().layers) {
        layers.push_back(native ? layer.to(dtype, device).native_convolution()
                                : layer.to(dtype, device));
    }
    return std::make_shared<const NeuralNetwork>(detail::Pairs{}, layers, net.pairs().activations);
}

/// The float32 interval inside [lo, hi] (nearest where it is empty), and the float64 interval
/// around [lo, hi] and the nearest float32 of its bounds, as host values.
void aux_boxes(const std::vector<double> &lo, const std::vector<double> &hi,
               std::vector<double> &in_lo, std::vector<double> &in_hi, std::vector<double> &out_lo,
               std::vector<double> &out_hi) {
    for (std::size_t i = 0; i < lo.size(); ++i) {
        float a = float(lo[i]), b = float(hi[i]);
        if (double(a) < lo[i]) {
            a = std::nextafter(a, std::numeric_limits<float>::infinity());
        }
        if (double(b) > hi[i]) {
            b = std::nextafter(b, -std::numeric_limits<float>::infinity());
        }
        const bool empty = a > b;
        in_lo.push_back(empty ? double(float(lo[i])) : double(a));
        in_hi.push_back(empty ? double(float(hi[i])) : double(b));
        out_lo.push_back(std::min(lo[i], double(float(lo[i]))));
        out_hi.push_back(std::max(hi[i], double(float(hi[i]))));
    }
}


// The default check -------------------------------------------------------------------------------

/// The point x moved into the interval of case k; none if x lies farther outside than the rounding
/// of the interval's ends to float32, or if the interval is empty.
std::optional<std::vector<double>> aux_moved(const std::vector<double> &lo,
                                             const std::vector<double> &hi, int64_t k,
                                             const std::vector<double> &x) {
    std::vector<double> moved;
    moved.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double l = lo[std::size_t(k) * x.size() + i], u = hi[std::size_t(k) * x.size() + i];
        if (!(x[i] >= double(float(l)) && x[i] <= double(float(u)))) {
            return std::nullopt;
        }
        moved.push_back(std::min(std::max(x[i], l), u));
        if (!(moved[i] >= l && moved[i] <= u)) {
            return std::nullopt;
        }
    }
    return moved;
}

/// Whether the output y lies in a polytope of case k.
bool aux_unsafe(const NnProperty &prop, int64_t k, const std::vector<double> &y) {
    const int64_t P = prop.A.shape()[0], K = prop.A.shape()[1], m = prop.A.shape()[2];
    const std::vector<double> A = prop.A.data(), b = prop.b.data();
    for (int64_t p = 0; p < P; ++p) {
        if (prop.poly_case[std::size_t(p)] != k) {
            continue;
        }
        // every row holds
        bool all = true;
        for (int64_t r = 0; r < K && all; ++r) {
            double s = 0;
            for (int64_t j = 0; j < m; ++j) {
                s += A[std::size_t((p * K + r) * m + j)] * y[std::size_t(j)];
            }
            all = s <= b[std::size_t(p * K + r)];
        }
        if (all) {
            return true;
        }
    }
    return false;
}

/// The confirm check without one: x moved into a case's interval, the first case first, has its
/// float64 output in a polytope of that case. x becomes the moved point, the output is returned.
std::optional<std::vector<double>>
aux_default_confirm(const NeuralNetwork &net, const NnProperty &prop, std::vector<double> &x) {
    const std::vector<double> lo = prop.lo.data(), hi = prop.hi.data();
    // the last evaluated point and its output: most cases leave x where it is
    std::vector<double> at, y;
    for (int64_t k = 0; k < prop.lo.shape()[0]; ++k) {
        std::optional<std::vector<double>> moved = aux_moved(lo, hi, k, x);
        if (!moved) {
            continue;
        }
        if (y.empty() || *moved != at) {
            at = std::move(*moved);
            y = net.evaluate(Tensor::like(net.pairs().layers[0].b, at, {1, int64_t(at.size())}))
                    .data();
        }
        if (aux_unsafe(prop, k, y)) {
            x = std::move(at);
            return y;
        }
    }
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The problem -------------------------------------------------------------------------------------

// NOLINT(length): one statement per member of the problem
NnProblem::NnProblem(const NeuralNetwork &net, const NnProperty &property,
                     const NnVerifyOptions &options, ConfirmFn confirm)
    : property_(property), options_(options), confirm_(std::move(confirm)) {
    // 1. the network for the bounds, in float64
    const DType exact = DType::float64; // NOLINT(backend): the bounds
    net_ = aux_network(net, exact, options.device, false);
    // 2. the network for the search, in the search dtype, which the options keep from here on
    const DType search = aux_search_dtype(options, *net_);
    options_.dtype = search;
    net32_ = aux_network(net, search, options.device, options.native_conv);
    // 3. outward rounding or not; the memory budgets: the options', else the default
    options_.outward_rounding = aux_outward(options, *net_, not_outward);
    memory_budget = options.memory_budget > 0 ? options.memory_budget : kBudget;
    batch_memory_budget =
        options.batch_memory_budget > 0 ? options.batch_memory_budget : memory_budget;
    // 4. the property's tensors
    aux_set_property(property);
    // 5. the margin of a verified row: at least the bounds' rounding, if they do not count it
    rounding = options_.outward_rounding == "on" ? 0.0 : priv_rounding_margin(*this);
    options_.verified_margin = std::max(options_.verified_margin, rounding);
}

// NOLINT(length): the property's tensors on both dtypes, one statement per member
void NnProblem::aux_set_property(const NnProperty &property) {
    // check inputs
    InputChecks checks;

    // 1. the property, and the tensors that the networks' dtypes are taken from
    property_ = property;
    const Tensor &like64 = net_->pairs().layers[0].b, &like32 = net32_->pairs().layers[0].b;
    // 2. the search intervals inside the property's and the outer intervals of the bounds
    std::vector<double> in_lo, in_hi, out_lo, out_hi;
    aux_boxes(property.lo.data(), property.hi.data(), in_lo, in_hi, out_lo, out_hi);
    const Shape box = property.lo.shape();
    // 3. the intervals as tensors, in the search dtype and in float64
    lo = Tensor::like(like32, in_lo, box);
    hi = Tensor::like(like32, in_hi, box);
    outer_lo = Tensor::like(like64, out_lo, box);

    // 4. the outer box's upper bound in float64
    outer_hi = Tensor::like(like64, out_hi, box);
    // 5. the numbers of the cases
    box_case = like64.arange_like(box[0]);
    search_case = like32.arange_like(box[0]);
    // 6. the polytopes in float64
    A = Tensor::like(like64, property.A.data(), property.A.shape());
    b = Tensor::like(like64, property.b.data(), property.b.shape());
    // 7. one number per polytope for its case
    std::vector<double> cases;
    cases.reserve(property.poly_case.size());

    // 8. the polytopes' cases from the property
    for (const int64_t k : property.poly_case) {
        cases.push_back(double(k));
    }

    // 9. the cases as a tensor in float64
    poly_case = Tensor::like(like64, cases, {int64_t(cases.size())});
    // 10. the polytopes and their cases in the search dtype
    A32_ = A.to(search_dtype());
    b32_ = b.to(search_dtype());
    poly_case32_ = poly_case.to(search_dtype());
    // 11. the polytopes of each case
    case_polys_.assign(std::size_t(box[0]), {});
    max_polys_ = 0;

    // 12. the polytopes of each case, in order
    for (std::size_t k = 0; k < property.poly_case.size(); ++k) {
        case_polys_[std::size_t(property.poly_case[k])].push_back(int64_t(k));
    }
    // 13. the most polytopes of a case
    for (const std::vector<int64_t> &list : case_polys_) {
        max_polys_ = std::max(max_polys_, int64_t(list.size()));
    }
    // 14. per case when that is cheaper than all of them per row
    const int64_t P = A.shape()[0], m = A.shape()[2];
    per_case_ = box[0] > 1 && max_polys_ * m < P;
}


// The confirm check -------------------------------------------------------------------------------

std::optional<std::vector<double>> NnProblem::confirm(const Tensor &x) {
    // 1. one more call
    ++confirm_calls;
    // 2. the point as float64 values
    std::vector<double> point = x.data();

    // 3. rounded to float32 and back
    for (double &v : point) {
        v = double(float(v));
    }
    // 4. the check of the caller, if there is one, else the default check, which moves the point
    std::optional<std::vector<double>> y =
        confirm_ ? confirm_(point) : aux_default_confirm(*net_, property_, point);
    // 5. a point that passes is remembered: verify answers "sat" for no other
    if (y) {
        confirmed = std::move(point);
    }
    // 6. the output of a point that passes
    return y;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
