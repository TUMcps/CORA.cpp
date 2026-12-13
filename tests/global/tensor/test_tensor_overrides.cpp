// test_tensor_overrides - a backend's native version of a derived operation agrees with the default
//
// The derived and fused operations with a hook in Tensor::Impl have a portable default made of
// core operations (global/tensor/derived.h). A backend may replace one by its own (eigen: expm and
// the fused primitives; torch: expm, sort, diag, the norms and the interval products). On every
// backend, the operation and its default give the same result within the agreement of ops.def.
// abs_sum and abs().sum(-1, true) are the same fold on lean, bit for bit; on eigen they differ in
// the last bits of the odd rows of an odd length (#157): Eigen peels the first entry of a stored
// row that starts off a packet boundary, but not of the expression |x|. So an eigen row sum
// depends on where the row lies in memory: the same row at another offset may sum to other bits.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/oracle/oracle_testing.h"
#include "global/tensor/derived.h"
#include "global/tensor/toy_backend.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Norm = Tensor::Norm;

/// a and b agree within rel times the largest entry of a (0: bit for bit).
void aux_agree(const std::string &what, const Tensor &a, const Tensor &b, double rel) {
    if (a.shape() != b.shape()) {
        check(false, what + ": the shapes differ");
        return;
    }
    if (rel == 0) {
        check(test::oracle::agree(what, a.to("cpu"), b.to("cpu")), what + ": the same bits");
        return;
    }
    const std::vector<double> x = a.data(), y = b.data();
    double largest = 0, diff = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        largest = std::max(largest, std::fabs(x[i]));
        diff = std::max(diff, std::fabs(x[i] - y[i]));
    }
    check(diff <= rel * largest,
          what + ": within " + std::to_string(rel) + " of the largest entry");
}

/// The tolerance of a sum or product of n terms: n u, with room for the order.
double aux_sum_bound(int64_t n) { return 4.0 * n * std::numeric_limits<double>::epsilon(); }

void aux_overrides(const std::string &b) {
    test::oracle::Random rnd(23);
    const Tensor A = rnd.matrix(6, 6) * 0.4, G = rnd.matrix(8, 6 * 11).reshape({8, 6, 11});
    const Tensor x = rnd.matrix(3, 9).round();
    // expm, where the backend has one (lean has none)
    if (b != "lean") {
        aux_agree(b + " expm", A.expm(), derived::expm(A), 1e-13);
    }
    aux_agree(b + " sort", x.sort(-1, true), derived::sort(x, -1, true), 0);
    const auto [v, i] = x.topk(4);
    const auto [dv, di] = derived::topk(x, 4, -1, true);
    aux_agree(b + " topk values", v, dv, 0);
    aux_agree(b + " topk indices", i, di, 0);
    const Tensor B = rnd.matrix(2, 3);
    aux_agree(b + " kron", A.kron(B), derived::kron(A, B), 0);
    for (const Norm ord : {Norm::one, Norm::inf, Norm::fro, Norm::two}) {
        aux_agree(b + " matrix_norm", G.matrix_norm(ord), derived::matrix_norm(G, ord),
                  aux_sum_bound(11));
    }
    for (const Norm ord : {Norm::one, Norm::inf, Norm::two}) {
        aux_agree(b + " vector_norm", G.vector_norm(ord, -2),
                  derived::vector_norm(G, ord, -2, false), aux_sum_bound(6));
    }
    // the convolution and its transpose: uneven padding, a stride, a dilation and two groups
    Tensor::ConvSpec spec;
    spec.stride = {2, 1};
    spec.dilation = {1, 2};
    spec.pads = {1, 0, 2, 1};
    spec.groups = 2;
    const Tensor image = rnd.matrix(3, 4 * 30).reshape({3, 4, 5, 6});
    const Tensor kernel = rnd.matrix(6, 2 * 9).reshape({6, 2, 3, 3});
    const Tensor maps = image.conv2d(kernel, spec);
    aux_agree(b + " conv2d", maps, derived::conv2d(image, kernel, spec), aux_sum_bound(18));
    aux_agree(b + " conv_transpose2d", maps.conv_transpose2d(kernel, {5, 6}, spec),
              derived::conv_transpose2d(maps, kernel, {5, 6}, spec), aux_sum_bound(18));
    const Tensor c = rnd.vector(6);
    aux_agree(b + " diag", c.diag(), derived::diag(c), 0);

    // the fused primitives, on a center (6) and generator rows (8, 11, 6)
    const Tensor cr = c.squeeze(-1), Gr = G.matrix_transpose();
    const auto [Mc, MG] = Tensor::zonotope_linear_map(A, cr, Gr);
    // the specifications take the center as a row (1, 6)
    const auto [ref_c, ref_g] = derived::zonotope_linear_map(A, cr, Gr);
    aux_agree(b + " zonotope_linear_map c", Mc, ref_c, aux_sum_bound(6));
    aux_agree(b + " zonotope_linear_map G", MG, ref_g, aux_sum_bound(6));
    const Tensor lo = rnd.matrix(6, 6), hi = lo + rnd.matrix(6, 6).abs();
    const auto [Tc, TG] = Tensor::zonotope_interval_map(lo, hi, cr, Gr);
    const auto [ref_tc, ref_tg] = derived::zonotope_interval_map(lo, hi, cr, Gr);
    aux_agree(b + " zonotope_interval_map c", Tc, ref_tc, aux_sum_bound(6));
    aux_agree(b + " zonotope_interval_map G", TG, ref_tg, aux_sum_bound(12));
    // a center for every member, (8, 6)
    const Tensor cb = (c.broadcast_to({8, 6, 1}) + G.sum(-1, true)).squeeze(-1);
    const auto [mean_c, mean_g] = Tensor::zonotope_linear_combination(cb, Gr, cb * 0.5, Gr * 3.0);
    const auto [ref_mc, ref_mg] = derived::zonotope_linear_combination(cb, Gr, cb * 0.5, Gr * 3.0);
    aux_agree(b + " zonotope_linear_combination c", mean_c, ref_mc, 0);
    aux_agree(b + " zonotope_linear_combination G", mean_g, ref_mg, 0);
    const auto [p, q] = Tensor::interval_matmul(lo, hi, A);
    const auto [dp, dq] = derived::interval_matmul(lo, hi, A);
    aux_agree(b + " interval_matmul inf", p, dp, aux_sum_bound(6));
    aux_agree(b + " interval_matmul sup", q, dq, aux_sum_bound(6));
    const auto [r, s] = Tensor::matmul_interval(A, lo, hi);
    const auto [dr, ds] = derived::matmul_interval(A, lo, hi);
    aux_agree(b + " matmul_interval inf", r, dr, aux_sum_bound(6));
    aux_agree(b + " matmul_interval sup", s, ds, aux_sum_bound(6));
    const auto [kept, rest] = Gr.girard_split(4);
    const auto [dkept, drest] = derived::girard_split(Gr, 4);
    aux_agree(b + " girard_split kept", kept, dkept, 0);
    aux_agree(b + " girard_split rest", rest, drest, 0);
    aux_agree(b + " abs_sum", G.abs_sum(), derived::abs_sum(G), aux_sum_bound(11));
}

/// Mixed magnitudes, so that the order of the sum shows in the bits: a normal number scaled by
/// 2^k for k in [-60, 60], with every seventh entry a subnormal and every eleventh a signed zero.
Tensor aux_adversarial(test::oracle::Random &rnd, int64_t rows, int64_t len) {
    std::vector<double> data(rows * len);
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double x = rnd.scalar();
        const int k = static_cast<int>(rnd.uniform(-60, 60));
        data[i] = i % 11 == 3 ? -0.0 : i % 7 == 2 ? x * 1e-310 : std::ldexp(x, k);
    }
    return Tensor::from_data(data, {rows, len});
}

/// The fused row sum of |x| against abs().sum(-1, true) on every length up to 70, adversarial
/// magnitudes, batches, an empty axis and non-finite numbers: bit for bit on lean only. The sum
/// over the rows against CORALean's fold: bit for bit on lean and eigen.
void aux_abs_sum_bits(const std::string &b) {
    test::oracle::Random rnd(29);
    const auto bound = [&](int64_t len) { return b == "lean" ? 0.0 : aux_sum_bound(len); };
    for (int64_t len = 0; len <= 70; ++len) {
        const Tensor x = rnd.matrix(9, len), y = aux_adversarial(rnd, 9, len);
        const std::string at = " " + std::to_string(len);
        aux_agree(b + " abs_sum normal" + at, x.abs_sum(), x.abs().sum(-1, true), bound(len));
        aux_agree(b + " abs_sum mixed" + at, y.abs_sum(), y.abs().sum(-1, true), bound(len));
    }
    const Tensor batch = aux_adversarial(rnd, 4 * 7, 13).reshape({4, 7, 13});
    aux_agree(b + " abs_sum batch", batch.abs_sum(), batch.abs().sum(-1, true), bound(13));
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Tensor odd =
        Tensor::from_data({1, -inf, 2, inf, -inf, 3, nan, 1, 0, 1e308, 1e308, -1e308}, {4, 3});
    if (b == "lean") {
        aux_agree(b + " abs_sum non-finite", odd.abs_sum(), odd.abs().sum(-1, true), 0);
    }
    // abs_sum_rows adds the rows from the last, as lean's fold: the same bits on lean and eigen
    for (int64_t m = 1; m <= 40; ++m) {
        const Tensor y = aux_adversarial(rnd, m, 7);
        const std::vector<double> d = y.data();
        std::vector<double> ref(7, 0.0);
        for (int64_t j = 0; j < 7; ++j) {
            for (int64_t i = m; i-- > 0;) {
                ref[j] = std::abs(d[i * 7 + j]) + ref[j];
            }
        }
        aux_agree(b + " abs_sum_rows " + std::to_string(m), y.abs_sum_rows(),
                  Tensor::from_data(ref, {7, 1}),
                  b.rfind("torch", 0) == 0 ? aux_sum_bound(m) : 0.0);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // the backends to test: those named on the command line, else the build's, lean and toy
    test::register_toy_backend("toy");
    std::vector<std::string> all(argv + 1, argv + argc);
    if (all.empty()) {
        all = test::backends();
        all.emplace_back("lean");
        all.emplace_back("toy");
    }
    for (const std::string &b : all) {
        const BackendScope scope(b);
        aux_overrides(b);
        aux_abs_sum_bits(b);
    }
    // the portable expm, which only the toy backend leaves in place, refuses non-square matrices
    const BackendScope toy("toy");
    test::refuses_all({
        {"expm of a vector", [] { test::vec({1.0, 2.0}).expm(); }, Error::dimension_mismatch,
         "Tensor.expm"},
        {"expm of a 2 x 3 matrix", [] { Tensor::ones({2, 3}).expm(); }, Error::dimension_mismatch,
         "Tensor.expm"},
    });
    return test::finish("tensor overrides");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
