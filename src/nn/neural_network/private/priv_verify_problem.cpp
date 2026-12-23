// priv_verify_problem - an instance prepared once for verify's strategies, and its candidate checks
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
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

constexpr double kInf = std::numeric_limits<double>::infinity();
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

/// The confirm check without one: the point lies in a case's interval and its float64 output in a
/// polytope of that case.
std::optional<std::vector<double>> aux_default_confirm(const NeuralNetwork &net,
                                                       const NnProperty &prop,
                                                       const std::vector<double> &x) {
    const int64_t n = int64_t(x.size()), C = prop.lo.shape()[0];
    const std::vector<double> lo = prop.lo.data(), hi = prop.hi.data();
    const std::vector<double> y =
        net.evaluate(Tensor::like(net.pairs().layers[0].b, x, {1, n})).data();
    const int64_t P = prop.A.shape()[0], K = prop.A.shape()[1], m = prop.A.shape()[2];
    const std::vector<double> A = prop.A.data(), b = prop.b.data();
    for (int64_t k = 0; k < C; ++k) {
        bool inside = true;
        for (int64_t i = 0; i < n; ++i) {
            inside = inside && x[std::size_t(i)] >= float(lo[std::size_t(k * n + i)]) &&
                     x[std::size_t(i)] <= float(hi[std::size_t(k * n + i)]);
        }
        if (!inside) {
            continue;
        }
        // some polytope of the case holds the output
        for (int64_t p = 0; p < P; ++p) {
            if (prop.poly_case[std::size_t(p)] != k) {
                continue;
            }
            bool all = true;
            for (int64_t r = 0; r < K && all; ++r) {
                double s = 0;
                for (int64_t j = 0; j < m; ++j) {
                    s += A[std::size_t((p * K + r) * m + j)] * y[std::size_t(j)];
                }
                all = s <= b[std::size_t(p * K + r)];
            }
            if (all) {
                return y;
            }
        }
    }
    return std::nullopt;
}

/// The cases in chunks of at most max_rows rows of polytopes each (K rows per polytope), in order.
std::vector<std::vector<int64_t>> aux_chunk_cases(const std::vector<std::vector<int64_t>> &polys,
                                                  int64_t K, int64_t max_rows) {
    std::vector<std::vector<int64_t>> chunks(1);
    int64_t rows = 0;
    for (std::size_t c = 0; c < polys.size(); ++c) {
        const int64_t mine = int64_t(polys[c].size()) * K;
        if (rows > 0 && rows + mine > max_rows) {
            chunks.emplace_back();
            rows = 0;
        }
        chunks.back().push_back(int64_t(c));
        rows += mine;
    }
    return chunks;
}

/// The property of some cases: their intervals and polytopes in turn (the values of all cases on
/// the host: lo_all, hi_all (n per case), A_all (K m per polytope), b_all (K per polytope)), the
/// cases renumbered in order.
NnProperty aux_sub_property(const NnProperty &property, const std::vector<int64_t> &cases,
                            const std::vector<std::vector<int64_t>> &polys,
                            const std::vector<double> &lo_all, const std::vector<double> &hi_all,
                            const std::vector<double> &A_all, const std::vector<double> &b_all) {
    // the sizes: dimension, constraints per polytope, and the polytopes' dimension
    const int64_t n = property.lo.shape()[1], K = property.A.shape()[1];
    const int64_t m = property.A.shape()[2];
    NnProperty sub;
    std::vector<double> lo_s, hi_s, A_s, b_s;
    // each case's interval and its polytopes in turn
    for (std::size_t j = 0; j < cases.size(); ++j) {
        const auto c = std::size_t(cases[j]);
        lo_s.insert(lo_s.end(), lo_all.begin() + std::ptrdiff_t(c) * n,
                    lo_all.begin() + std::ptrdiff_t(c + 1) * n);
        hi_s.insert(hi_s.end(), hi_all.begin() + std::ptrdiff_t(c) * n,
                    hi_all.begin() + std::ptrdiff_t(c + 1) * n);
        for (const int64_t p : polys[c]) {
            A_s.insert(A_s.end(), A_all.begin() + p * K * m, A_all.begin() + (p + 1) * K * m);
            b_s.insert(b_s.end(), b_all.begin() + p * K, b_all.begin() + (p + 1) * K);
            sub.poly_case.push_back(int64_t(j));
        }
    }
    // the intervals and the polytopes as tensors
    const auto C = int64_t(cases.size()), P = int64_t(sub.poly_case.size());
    sub.lo = Tensor::like(property.lo, lo_s, {C, n});
    sub.hi = Tensor::like(property.hi, hi_s, {C, n});
    sub.A = Tensor::like(property.A, A_s, {P, K, m});
    sub.b = Tensor::like(property.b, b_s, {P, K});
    return sub;
}

/// The slots of each row (Q per row): the polytopes of its case c, then padding slots (0), and
/// which slots hold a polytope.
void aux_pad_slots(const std::vector<std::vector<int64_t>> &polys, const std::vector<double> &c,
                   int64_t S, int64_t Q, std::vector<int64_t> &poly, std::vector<double> &valid) {
    for (std::size_t s = 0; s < std::size_t(S); ++s) {
        const std::vector<int64_t> &list = polys[std::size_t(c[s])];
        for (std::size_t j = 0; j < list.size(); ++j) {
            poly[s * std::size_t(Q) + j] = list[j];
            valid[s * std::size_t(Q) + j] = 1.0;
        }
    }
}

/// The rows of the losses that are at most 0, the least first, at most max of them.
std::vector<int64_t> aux_candidate_rows(const std::vector<double> &values, int64_t max) {
    std::vector<int64_t> rows;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] <= 0) {
            rows.push_back(int64_t(i));
        }
    }
    std::stable_sort(rows.begin(), rows.end(), [&](int64_t a, int64_t b) {
        return values[std::size_t(a)] < values[std::size_t(b)];
    });
    if (int64_t(rows.size()) > max) {
        rows.resize(std::size_t(max));
    }
    return rows;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The problem -------------------------------------------------------------------------------------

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
    // 3. the memory budgets: the options', else the default and the memory budget
    memory_budget = options.memory_budget > 0 ? options.memory_budget : kBudget;
    batch_memory_budget =
        options.batch_memory_budget > 0 ? options.batch_memory_budget : memory_budget;
    // 4. the property's tensors
    aux_set_property(property);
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


// The cases in chunks -----------------------------------------------------------------------------

std::vector<std::vector<int64_t>> NnProblem::case_chunks(int64_t max_rows) const {
    // check inputs
    InputChecks checks;

    // 1. the numbers of polytopes and rows
    const int64_t P = A.shape()[0], K = A.shape()[1];
    // 2. none for few rows: the bounding takes them all at once
    if (!per_case_ || P * K <= max_rows) {
        return {};
    }
    // 3. the cases in chunks that hold at most max_rows rows
    return aux_chunk_cases(case_polys_, K, max_rows);
}

NnProblem NnProblem::subproblem(const std::vector<int64_t> &cases) const {
    // check inputs
    InputChecks checks;

    // 1. the property's values on the host, read once for all the chunks
    if (!host_) {
        host_ = std::make_shared<HostProperty>(HostProperty{
            property_.lo.data(), property_.hi.data(), property_.A.data(), property_.b.data()});
    }
    // 2. the cases' intervals, their polytopes, the cases renumbered in order
    const NnProperty sub =
        aux_sub_property(property_, cases, case_polys_, host_->lo, host_->hi, host_->A, host_->b);
    // 3. the problem of it with the same networks, options and check
    return {*this, sub};
}

NnProblem::NnProblem(const NnProblem &parent, const NnProperty &property)
    : memory_budget(parent.memory_budget), batch_memory_budget(parent.batch_memory_budget),
      deadline(parent.deadline), net_(parent.net_), net32_(parent.net32_),
      options_(parent.options_), confirm_(parent.confirm_) {
    // 1. the tensors of the property
    aux_set_property(property);
}

NnProblem::CaseMargins NnProblem::aux_case_margins(const Tensor &y, const Tensor &cases) const {
    // check inputs
    InputChecks checks;

    // 1. the numbers of rows, slots, constraints and dimensions
    const int64_t S = y.shape()[0], Q = max_polys_, K = A32_.shape()[1], m = A32_.shape()[2];
    // 2. each row's slots: the polytopes of its case, padded to Q
    const std::vector<double> c = cases.data();
    CaseMargins out;
    out.poly.assign(std::size_t(S * Q), 0);

    // 3. which slots hold a polytope
    std::vector<double> valid(std::size_t(S * Q), 0.0);
    // 4. the polytopes of each row's case
    aux_pad_slots(case_polys_, c, S, Q, out.poly, valid);
    // 5. A_k y - b_k of the slots, one batched product per row
    const Tensor rows = A32_.take(out.poly, 0).reshape({S, Q * K, m});
    out.margin = rows.matmul(y.expand_dims(-1)).squeeze(-1).reshape({S, Q, K}) -
                 b32_.take(out.poly, 0).reshape({S, Q, K});
    // 6. which slots hold a polytope
    out.valid = Tensor::like(y, valid, {S, Q});
    // 7. the margins
    return out;
}

Tensor NnProblem::loss(const Tensor &y, const Tensor &cases) const {
    // 1. per case: the worst row of each of the case's polytopes, the best of them
    if (per_case_) {
        const CaseMargins cm = aux_case_margins(y, cases);
        const Tensor worst = cm.margin.max(2);
        return Tensor::where(cm.valid, worst, worst.full_like(worst.shape(), kInf)).min(1);
    }
    // 2. the margins of the rows of every polytope
    const int64_t S = y.shape()[0], P = A32_.shape()[0], K = A32_.shape()[1];
    const Tensor margin = y.matmul(A32_.reshape({P * K, A32_.shape()[2]}).matrix_transpose())
                              .reshape({S, P, K})
                              .subtract(b32_);
    // 3. the worst row of each polytope, and the polytopes of the case
    const Tensor worst = margin.max(2);
    const Tensor mine = cases.expand_dims(1).equal(poly_case32_.expand_dims(0));
    // 4. the best polytope of the case
    return Tensor::where(mine, worst, worst.full_like(worst.shape(), kInf)).min(1);
}

std::optional<std::vector<double>> NnProblem::confirm(const Tensor &x) {
    // 1. one more call
    ++confirm_calls;
    // 2. the float32 point as float64 values
    std::vector<double> point = x.data();

    // 3. the point rounded to float32 and back
    for (double &v : point) {
        v = double(float(v));
    }
    // 4. the check of the caller, if there is one, else the default check
    std::optional<std::vector<double>> y =
        confirm_ ? confirm_(point) : aux_default_confirm(*net_, property_, point);
    // 5. a point that passes is remembered: verify answers "sat" for no other
    if (y) {
        confirmed = std::move(point);
    }
    // 6. the output of a point that passes
    return y;
}

int64_t NnProblem::attack_batch() const {
    // 1. the elements of the input, and the work of the layers
    int64_t elements = net_->input_dim();
    int64_t work = 0;
    // 2. the values and gradients of every layer, and the largest patches of a product
    for (const Layer &layer : net_->pairs().layers) {
        elements += 2 * layer.outputs();
        work = std::max(work, layer.work());
    }
    // 3. twice the largest work
    elements += 2 * work;
    // 4. the rows the memory holds, four copies of the elements each
    const int64_t itemsize = search_dtype() == DType::float32 ? 4 : 8; // NOLINT(backend): bytes
    return std::max<int64_t>(1, batch_memory_budget / (4 * elements * itemsize));
}


// Candidates --------------------------------------------------------------------------------------

bool priv_confirm_rows(NnProblem &problem, const Tensor &x, const Tensor &loss,
                       AttackResult &result) {
    // 1. the candidates: the rows of a loss at most 0, the least first, at most max_candidates
    const std::vector<int64_t> rows =
        aux_candidate_rows(loss.data(), problem.options().max_candidates);
    // 2. each candidate through the confirm check, the first that passes is the result
    for (const int64_t i : rows) {
        ++result.candidates;
        const Tensor point = x.slice(0, i, i + 1).squeeze(0);
        if (auto y = problem.confirm(point)) {
            result.x = point.data();
            for (double &v : result.x) {
                v = double(float(v));
            }
            result.y = *y;
            return true;
        }
    }
    // 3. none passes
    return false;
}

// NOLINT(length): the one-chunk case and the loop over the chunks
bool priv_check_points(NnProblem &problem, const Tensor &x, const Tensor &cases,
                       AttackResult &result) {
    // 1. no point, no candidate
    if (x.shape()[0] == 0) {
        return false;
    }
    // 2. in the search dtype, clamped into the case's float32 interval
    const Tensor index = cases.to(problem.lo.dtype());
    const Tensor x32 = x.to(problem.lo.dtype())
                           .maximum(problem.lo.take(index, 0))
                           .minimum(problem.hi.take(index, 0));
    // 3. chunks of a quarter of the attack's batch
    const int64_t S = x32.shape()[0], chunk = std::max<int64_t>(1, problem.attack_batch() / 4);
    // 4. one chunk: all at once
    if (S <= chunk) {
        const Tensor loss = problem.loss(problem.search_net().evaluate(x32), index);
        return priv_confirm_rows(problem, x32, loss, result);
    }
    // 5. the chunks in turn, the deadline checked between them
    for (int64_t start = 0; start < S; start += chunk) {
        // the chunk's losses and its candidates
        check_deadline(problem.deadline);
        const int64_t stop = std::min(S, start + chunk);
        const Tensor xs = x32.slice(0, start, stop);
        const Tensor loss =
            problem.loss(problem.search_net().evaluate(xs), index.slice(0, start, stop));
        if (priv_confirm_rows(problem, xs, loss, result)) {
            return true;
        }
    }
    // 6. no candidate passes
    return false;
}


std::vector<int64_t> priv_rows_of(const std::vector<int64_t> &flat, int64_t cols) {
    // 1. the rows, one per flat index
    std::vector<int64_t> rows;
    rows.reserve(flat.size());
    // 2. each flat index divided by the number of columns
    for (const int64_t f : flat) {
        rows.push_back(f / cols);
    }
    // 3. the rows
    return rows;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
