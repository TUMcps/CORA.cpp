// priv_verify_case_chunks - verify on many cases, a chunk of them at a time
//
// A property of thousands of input intervals with few polytopes each (nn4sys' lindex) is verified
// in chunks: each holds the intervals of some cases in order, at most kCaseChunkRows rows of
// polytopes, and is a problem of its own on the same networks. The cases are independent, so the
// property is unsat where every case was in an unsat chunk, and a counterexample of one chunk is
// one of the property.
//
// Syntax:
//           auto chunks = problem.case_chunks(kCaseChunkRows);
//           std::string status = priv_verify_chunks(problem, chunks, deadline, stats, found);
//
// See also: verify.cpp, priv_verify_problem.cpp, priv_verify.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes one input interval
// CORA.cpp: coracpp/neuralNetwork/verify_case_chunks

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/progress.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

} // namespace


// ===========================================  MAIN  =========================================== //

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


// The branch and bound of the chunks --------------------------------------------------------------

// NOLINT(length): the loop over the chunks, which returns at the first that is not verified
std::string priv_verify_chunks(NnProblem &problem, const std::vector<std::vector<int64_t>> &chunks,
                               double deadline, std::map<std::string, double> &stats,
                               AttackResult &found) {
    // 1. the options of every chunk's bounding
    const NnVerifyOptions &o = problem.options();

    // 2. the cases verified so far
    std::vector<bool> verified(std::size_t(problem.box_case.shape()[0]), false);

    // 3. chunk by chunk: its bounding, its branch and bound, the points and counts it adds
    for (const std::vector<int64_t> &chunk : progress(chunks, "chunks")) {
        check_deadline(deadline);
        NnProblem sub = problem.subproblem(chunk);
        sub.deadline = deadline;
        const std::unique_ptr<Bounding> bounding = priv_make_bounding(o.bounding_method, o);
        if (!bounding->prepare(sub)) {
            return "unknown";
        }
        const std::string status = bounding->branch_and_bound(sub, deadline, stats, found);
        problem.confirm_calls += sub.confirm_calls;
        problem.confirmed = sub.confirmed;
        stats["case_chunks"] += 1;
        if (status != "unsat") {
            return status;
        }
        for (const int64_t c : chunk) {
            verified[std::size_t(c)] = true;
        }
    }

    // 4. unsat only if every case was in a verified chunk
    const bool all = std::find(verified.begin(), verified.end(), false) == verified.end();
    return all ? "unsat" : "unknown";
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
