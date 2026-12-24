// priv_verify_points - the points that verify's searches propose: their loss and their check
//
// The loss of a point is the largest row A_k y - b_k of the best polytope of its case, at most 0
// inside the unsafe set. A point with such a loss, the least first, is a candidate and goes to
// NnProblem::confirm; only a point that passes there is a counterexample. What this file computes
// decides which points are asked, never what the answer is: an error here can lose a counterexample
// and cannot make a verdict wrong.
//
// Syntax:
//           Tensor l = problem.loss(y, cases);
//           bool found = priv_check_points(problem, x, cases, result);
//
// See also: priv_verify_problem.cpp (confirm), priv_verify_attacks.cpp, priv_verify.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the candidates of CORA's verify in batches of cases, suggestion code
// CORA.cpp: coracpp/neuralNetwork/verify_points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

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

// The loss ----------------------------------------------------------------------------------------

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

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
