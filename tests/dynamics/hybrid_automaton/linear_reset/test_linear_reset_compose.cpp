// test_linear_reset_compose - eye, lift, synchronize, resolve and nonlinear_reset of LinearReset
//
// On random resets, states and inputs (fixed seeds): a lifted reset maps its block as the reset and
// keeps or zeroes the rest; synchronized lifts of disjoint blocks map each block by its reset;
// resolving the inputs equals evaluating with the inputs the binds give; the nonlinear form maps
// as the reset. CORA's unit test of resolve, without the feedthrough D and the output offset.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/eye.m
// CORA: hybridDynamics/@linearReset/lift.m
// CORA: hybridDynamics/@linearReset/synchronize.m
// CORA: hybridDynamics/@linearReset/resolve.m
// CORA: hybridDynamics/@linearReset/nonlinearReset.m
// PROPERTY: hybridDynamics/@linearReset/eye.m
// PROPERTY: hybridDynamics/@linearReset/lift.m
// PROPERTY: hybridDynamics/@linearReset/synchronize.m
// PROPERTY: hybridDynamics/@linearReset/resolve.m
// PROPERTY: hybridDynamics/@linearReset/nonlinearReset.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random matrix (r, c) with entries in [-1, 1].
Tensor aux_matrix(Rng &rng, int64_t r, int64_t c) {
    return Tensor::from_data(rng.uniform(std::size_t(r * c), -1.0, 1.0), {r, c});
}

/// A random vector (n) with entries in [-1, 1].
Tensor aux_vector(Rng &rng, int64_t n) {
    return Tensor::from_data(rng.uniform(std::size_t(n), -1.0, 1.0), {n});
}

/// The entries idx of x.
Tensor aux_pick(const Tensor &x, const std::vector<int64_t> &idx) {
    const std::vector<double> v = x.data();
    std::vector<double> out;
    out.reserve(idx.size());
    for (const int64_t i : idx) {
        out.push_back(v[std::size_t(i)]);
    }
    return vec(out);
}

/// eye: x+ = x for every x and u.
void eye_maps_identically() {
    Rng rng(4);
    const LinearReset I = LinearReset::eye(3, 2);
    for (int k = 0; k < 10; ++k) {
        const Tensor x = aux_vector(rng, 3);
        check(close(I.evaluate(x, aux_vector(rng, 2)), x, 0), "eye: x+ = x");
    }
    check(I.input_dim() == 2 && LinearReset::eye(2, 0).input_dim() == 0, "eye: the inputs");
    check(test::raises([] { (void)LinearReset::eye(0); }, Error::wrong_value), "eye: n >= 1");
}

/// lift: the block maps by the reset, the other states keep their value or become 0.
void lift_maps_the_block() {
    Rng rng(5);
    const std::vector<int64_t> sb{3, 1}, ib{2}, rest{0, 2, 4};
    for (int k = 0; k < 20; ++k) {
        const LinearReset r(aux_matrix(rng, 2, 2), aux_matrix(rng, 2, 1), aux_vector(rng, 2));
        const Tensor x = aux_vector(rng, 5), u = aux_vector(rng, 3);
        const Tensor direct = r.evaluate(aux_pick(x, sb), aux_pick(u, ib));
        const Tensor kept = r.lift(5, 3, sb, ib, true).evaluate(x, u);
        const Tensor zeroed = r.lift(5, 3, sb, ib, false).evaluate(x, u);
        check(close(aux_pick(kept, sb), direct, 1e-12) &&
                  close(aux_pick(kept, rest), aux_pick(x, rest), 0) &&
                  close(aux_pick(zeroed, sb), direct, 1e-12) &&
                  close(aux_pick(zeroed, rest), {0, 0, 0}, 0),
              "lift: the block by the reset, the rest kept or 0");
    }
    const LinearReset q(Tensor::ones({1, 2}));
    check(test::raises([&] { (void)q.lift(3, 0, {0, 1}, {}, true); }, Error::not_supported),
          "lift: a reset that changes the number of states");
}

/// synchronize: lifted resets of disjoint blocks plus the identity on the rest map each block.
void synchronize_maps_each_block() {
    Rng rng(6);
    for (int k = 0; k < 20; ++k) {
        const LinearReset r1(aux_matrix(rng, 2, 2), aux_matrix(rng, 2, 1), aux_vector(rng, 2));
        const LinearReset r2(aux_matrix(rng, 1, 1), aux_matrix(rng, 1, 1), aux_vector(rng, 1));
        const LinearReset s = LinearReset::synchronize(
            {r1.lift(4, 2, {0, 1}, {0}, false), r2.lift(4, 2, {3}, {1}, false)}, {2});
        const Tensor x = aux_vector(rng, 4), u = aux_vector(rng, 2);
        const Tensor y = s.evaluate(x, u);
        check(
            close(aux_pick(y, {0, 1}), r1.evaluate(aux_pick(x, {0, 1}), aux_pick(u, {0})), 1e-12) &&
                close(aux_pick(y, {3}), r2.evaluate(aux_pick(x, {3}), aux_pick(u, {1})), 1e-12) &&
                close(aux_pick(y, {2}), aux_pick(x, {2}), 0),
            "synchronize: each block by its reset, the identity state kept");
    }
    check(test::raises([] { (void)LinearReset::synchronize({}); }, Error::wrong_value),
          "synchronize: at least one reset");
}

/// resolve: CORA's unit test without D and k, and random binds against direct evaluation.
void resolve_binds_the_inputs() {
    // CORA's test_linearReset_resolve: component 0 reads output 0 of component 1 and global input 0
    const Tensor B = Tensor::from_data({1, -1, 0, 2, -2, 0, 3, -3, 0, 0, 0, 4, 0, 0, 5}, {5, 3});
    const LinearReset r(Tensor::zeros({5, 5}), B, Tensor::zeros({5}));
    const Tensor C1 = Tensor::from_data({1, 2, 3, 0, 0}, {1, 5});
    const Tensor C2 = Tensor::from_data({0, 0, 0, -1, -2}, {1, 5});
    const LinearReset res =
        r.resolve({C1, C2}, {{InputBind{1, 0}, InputBind{-1, 0}}, {InputBind{0, 0}}});
    const Tensor A_expected = Tensor::from_data(
        {0, 0, 0, -1, -2, 0, 0, 0, -2, -4, 0, 0, 0, -3, -6, 4, 8, 12, 0, 0, 5, 10, 15, 0, 0},
        {5, 5});
    check(close(res.A(), A_expected, 1e-15) && res.B() &&
              close(res.B()->reshape({5}), {-1, -2, -3, 0, 0}, 1e-15),
          "resolve: CORA's unit test (D = 0, k = 0)");
    // random: the resolved reset with the global inputs equals the reset with the bound slots
    Rng rng(7);
    for (int k = 0; k < 20; ++k) {
        const LinearReset s(aux_matrix(rng, 3, 3), aux_matrix(rng, 3, 3), aux_vector(rng, 3));
        const Tensor Ca = aux_matrix(rng, 2, 3), Cb = aux_matrix(rng, 1, 3);
        const std::vector<std::vector<InputBind>> binds{{InputBind{1, 0}, InputBind{-1, 1}},
                                                        {InputBind{-1, 1}}};
        const Tensor x = aux_vector(rng, 3), g = aux_vector(rng, 2);
        const double ya = Cb.matmul(x.reshape({3, 1})).item(), gv = g.data()[1];
        const Tensor slots = vec({ya, gv, gv});
        check(close(s.resolve({Ca, Cb}, binds).evaluate(x, g), s.evaluate(x, slots), 1e-12),
              "resolve: the global inputs and the bound outputs");
    }
}

/// The nonlinear form maps as the reset.
void nonlinear_form_maps_alike() {
    Rng rng(8);
    for (int k = 0; k < 10; ++k) {
        const LinearReset r(aux_matrix(rng, 2, 3), aux_matrix(rng, 2, 1), aux_vector(rng, 2));
        const NonlinearReset f = r.nonlinear_reset();
        const Tensor x = aux_vector(rng, 3), u = aux_vector(rng, 1);
        check(f.pre_state_dim() == 3 && f.post_state_dim() == 2 && f.input_dim() == 1 &&
                  close(f.evaluate(x, u), r.evaluate(x, u), 1e-12),
              "nonlinear_reset: the same map");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    eye_maps_identically();
    lift_maps_the_block();
    synchronize_maps_each_block();
    resolve_binds_the_inputs();
    nonlinear_form_maps_alike();
    return test::finish("linear reset: eye, lift, synchronize, resolve, nonlinear_reset");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
