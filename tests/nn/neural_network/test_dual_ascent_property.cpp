// test_dual_ascent_property - the ascent on a dual's multipliers proposes admissible, better ones
//
// Random linear programs min w beta over |beta| <= 1 with C beta <= d (fixed seed) that hold a
// known point beta0. priv_ascent_joint climbs their dual -|w + lambda C|_1 - lambda d: the
// multipliers it returns are at least 0, their value is at least that at the start and at most w
// beta0 (weak duality), without steps they are the start, and on a program solved by hand they
// reach the optimum.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/dual_ascent

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random numbers of the shape.
Tensor aux_random(Rng &rng, const std::vector<int64_t> &shape) {
    int64_t n = 1;
    for (const int64_t s : shape) {
        n *= s;
    }
    std::vector<double> v(static_cast<std::size_t>(n));
    rng.normal(v.data(), v.size(), 1.0);
    return Tensor::from_data(v, shape);
}

/// The multipliers after the ascent of the dual of w (1, 1, q), C (1, p, q) and d (1, p).
Tensor aux_climb(const Tensor &w, const Tensor &C, const Tensor &d, const Tensor &start, double lr,
                 int64_t iterations) {
    const Tensor steps = Tensor::from_data({lr}, {1, 1, 1});
    return priv_ascent_joint(start, steps, iterations, [&](const Tensor &lambda, bool with_grad) {
        Tensor sum;
        const Tensor v = priv_dual_value(w, C, d, lambda, &sum);
        const Tensor g = with_grad
                             ? sum.sign().negative().matmul(C.matrix_transpose()) - d.expand_dims(1)
                             : Tensor();
        return std::pair{v, g};
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    // random programs with the known point beta0
    for (int i = 0; i < 50; ++i) {
        const std::string what = "program " + std::to_string(i);
        const int64_t p = 1 + i % 4, q = 2 + i % 5;
        const Tensor w = aux_random(rng, {1, 1, q}), C = aux_random(rng, {1, p, q});
        const Tensor beta0 = aux_random(rng, {1, q, 1}).maximum(-1.0).minimum(1.0);
        const Tensor d = C.matmul(beta0).reshape({1, p}) + aux_random(rng, {1, p}).abs() * 0.1;
        const Tensor start = aux_random(rng, {1, 1, p}).abs();
        // the proposal is admissible, no worse than the start and below the known point's value
        const Tensor best = aux_climb(w, C, d, start, 0.1, 40);
        const double value = priv_dual_value(w, C, d, best, nullptr).item();
        check(best.min().item() >= 0, what + ": the multipliers are at least 0");
        check(value >= priv_dual_value(w, C, d, start, nullptr).item(),
              what + ": no worse than the start");
        check(value <= w.matmul(beta0).item() + 1e-9, what + ": weak duality");
        // no steps
        check((aux_climb(w, C, d, start, 0.1, 0) - start).abs().max().item() == 0,
              what + ": the start without steps");
    }

    // min beta over -beta <= -0.5: 0.5, at the multiplier 1
    const Tensor w = Tensor::from_data({1.0}, {1, 1, 1}), C = Tensor::from_data({-1.0}, {1, 1, 1});
    const Tensor d = Tensor::from_data({-0.5}, {1, 1});
    const Tensor best = aux_climb(w, C, d, w.zeros_like(), 0.1, 100);
    check(std::abs(best.item() - 1.0) < 0.05, "the multiplier of the program by hand");
    check(priv_dual_value(w, C, d, best, nullptr).item() > 0.45, "its value");
    return test::finish("dual ascent property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
