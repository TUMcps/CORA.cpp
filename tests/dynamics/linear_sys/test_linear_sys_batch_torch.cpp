// test_linear_sys_batch_torch - automatic batching ("vmap"): one call for the batch or per member
//
// linear_sys is written for one set and one system, and one call over a batch of sets, of systems,
// or of both equals one call per member, each a batch of one. alg::Standard makes its choices in
// float64, on the CPU if the device may have none ("mps", which this cannot run); the device
// "meta", without values, shows where they go.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_testing.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using test::lin::kAlgorithms;
using test::lin::name;

double max_diff(const torch::Tensor &a, const torch::Tensor &b) {
    return (a.to(torch::kCPU) - b.to(torch::kCPU)).abs().max().item<double>();
}

/// A set from a centre `(..., n)` and generators `(..., n, m)`.
Zonotope make_set(const torch::Tensor &c, const torch::Tensor &G) {
    return {from_torch(c), from_torch(G.transpose(-1, -2))}; // generators as rows
}

ReachSet<> run(const torch::Tensor &A, const torch::Tensor &c, const torch::Tensor &G,
               const std::string &a) {
    return LinearSys(from_torch(A))
        .reach({.initial_set = make_set(c, G), .t_final = 1.0}, test::lin::algorithm(a, 0.1, 8));
}

/// Whether member `b` of `batched` is the batch of one `single`, for every step.
bool member_is(const ReachSet<> &batched, int64_t b, const ReachSet<> &single) {
    for (std::size_t k = 0; k < single.time_interval.size(); ++k) {
        if (max_diff(to_torch(batched.time_interval[k].center())[b],
                     to_torch(single.time_interval[k].center())[0]) > 1e-12 ||
            max_diff(to_torch(batched.time_interval[k].generators())[b],
                     to_torch(single.time_interval[k].generators())[0]) > 1e-12) {
            return false;
        }
    }
    for (std::size_t k = 0; k < single.time_point.size(); ++k) {
        if (max_diff(to_torch(batched.time_point[k].generators())[b],
                     to_torch(single.time_point[k].generators())[0]) > 1e-12) {
            return false;
        }
    }
    return true;
}

void batches(const torch::TensorOptions &opts, const std::string &where) {
    const int64_t n = 3, m = 4, S = 3;
    const torch::Tensor A = torch::randn({n, n}, opts) * 0.5;
    const torch::Tensor As = torch::randn({S, n, n}, opts) * 0.5;
    const torch::Tensor cs = torch::randn({S, n}, opts), Gs = torch::randn({S, n, m}, opts);

    for (const std::string &algorithm : kAlgorithms) {
        // the algorithms run on one system, on a batch and on both
        const std::string what = where + ": " + name(algorithm);
        const ReachSet<> sets = run(A, cs, Gs, algorithm);
        const ReachSet<> systems = run(As, cs[0], Gs[0], algorithm);
        const ReachSet<> both = run(As, cs, Gs, algorithm);
        // against batches of one: a set without a batch takes the proven steps of alg::Standard
        for (int64_t b = 0; b < S; ++b) {
            const torch::Tensor Ab = As.narrow(0, b, 1), cb = cs.narrow(0, b, 1),
                                Gb = Gs.narrow(0, b, 1);
            check(member_is(sets, b, run(A, cb, Gb, algorithm)),
                  what + ": a batch of sets, member " + std::to_string(b));
            check(member_is(systems, b, run(Ab, cs[0], Gs[0], algorithm)),
                  what + ": a batch of systems, member " + std::to_string(b));
            check(member_is(both, b, run(Ab, cb, Gb, algorithm)),
                  what + ": sets and systems together, member " + std::to_string(b));
        }
    }
}

/// Two batch dimensions, and a batch of one, go through unchanged.
void shapes(const torch::TensorOptions &opts, const std::string &where) {
    const int64_t n = 2, m = 3;
    const torch::Tensor A = torch::randn({n, n}, opts) * 0.5;
    const ReachSet<> grid =
        run(A, torch::randn({2, 3, n}, opts), torch::randn({2, 3, n, m}, opts), "standard");
    check(to_torch(grid.time_interval[0].center()).sizes().vec() == std::vector<int64_t>({2, 3, n}),
          where + ": two batch dimensions");
    const ReachSet<> one =
        run(A, torch::randn({1, n}, opts), torch::randn({1, n, m}, opts), "standard");
    check(to_torch(one.time_point[0].center()).size(0) == 1, where + ": a batch of one");
}

// A Device without float64 ------------------------------------------------------------------------

/// The choices are computed on the device of the sets, but on the CPU for one that may have no
/// float64: here "meta", whose tensors have no values to copy there. Their results go back in the
/// type of the sets, never in float64.
void the_choices_of_a_device() {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat);
    const Tensor here = from_torch(torch::ones({2, 1}, opts));
    const Tensor there = from_torch(torch::ones({2, 1}, opts.device(torch::kMeta)));
    const Tensor choice = priv_batch_exact(here);
    check(choice.dtype() == DType::float64 && choice.device() == here.device(),
          "cpu: a choice in float64");
    check(test::throws([&] { (void)priv_batch_exact(there); }), "meta: the values go to the CPU");
    const Tensor back = priv_batch_like(choice, there);
    check(back.dtype() == DType::float32 && back.device() == "meta" && back.shape() == Shape{2, 1},
          "meta: the results in the type of the sets");
}

/// A device without values: numbers get there in its type, and a reach, which reads values, throws.
void the_device_meta() {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat).device(torch::kMeta);
    const Tensor A = from_torch(torch::empty({2, 2}, opts));
    const Tensor there = Tensor::like(A, {1.0, 2.0}, {2, 1});
    check(there.device() == "meta" && there.dtype() == DType::float32 &&
              A.matmul(there).shape() == Shape{2, 1},
          "meta: numbers move there in the type of the tensor");
    const Zonotope X0(from_torch(torch::empty({2}, opts)), from_torch(torch::empty({1, 2}, opts)));
    check(test::throws([&] {
              (void)LinearSys(A).reach({.initial_set = X0, .t_final = 1.0},
                                       test::lin::algorithm("standard", 0.1, 3));
          }),
          "meta: a reach throws");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    std::vector<torch::TensorOptions> all{torch::TensorOptions().dtype(torch::kDouble)};
    std::vector<std::string> names{"cpu"};
    if (torch::cuda::is_available()) {
        all.emplace_back(torch::TensorOptions().dtype(torch::kDouble).device(torch::kCUDA, 0));
        names.emplace_back("gpu");
    }
    const BackendScope torch_backend("torch");
    torch::manual_seed(7);
    for (std::size_t i = 0; i < all.size(); ++i) {
        batches(all[i], names[i]);
        shapes(all[i], names[i]);
    }
    the_choices_of_a_device();
    the_device_meta();
    return test::finish("linear_sys batch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
