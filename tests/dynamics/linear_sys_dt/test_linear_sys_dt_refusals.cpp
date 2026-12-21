// test_linear_sys_dt_refusals - the matrices and signals that LinearSysDT refuses
//
// An offset, E, C, D, k or F of the wrong shape is refused by the constructor with
// wrong_input_in_constructor; an offset written as a column is the vector; a signal of a shape that
// none of the forms (a vector, a row per step, a row per step and run) has is refused by simulate
// with dimension_mismatch, and the forms that are valid give the same runs.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::optional<Tensor> kNone = std::nullopt;

/// A system of two states, one input and two outputs with all matrices given, one of them replaced.
LinearSysDT aux_system(const std::optional<Tensor> &c = std::nullopt,
                       const std::optional<Tensor> &C = std::nullopt,
                       const std::optional<Tensor> &D = std::nullopt,
                       const std::optional<Tensor> &k = std::nullopt,
                       const std::optional<Tensor> &E = std::nullopt,
                       const std::optional<Tensor> &F = std::nullopt) {
    return LinearSysDT(Tensor({{0.9, 0.1}, {0.0, 0.8}}), Tensor({{1.0}, {0.5}}),
                       c ? c : std::optional<Tensor>(Tensor({0.1, 0.0})),
                       C ? C : std::optional<Tensor>(Tensor({{1.0, 0.0}, {0.0, 1.0}})),
                       D ? D : std::optional<Tensor>(Tensor({{0.0}, {0.0}})),
                       k ? k : std::optional<Tensor>(Tensor({0.0, 0.0})),
                       E ? E : std::optional<Tensor>(Tensor({{1.0}, {0.0}})),
                       F ? F : std::optional<Tensor>(Tensor({{0.0}, {1.0}})), 0.1);
}

/// The constructor refuses each matrix of the wrong shape.
void constructor() {
    check(!raises([] { (void)aux_system(); }, Error::wrong_input_in_constructor),
          "all matrices of the right shape");
    check(raises([] { (void)aux_system(Tensor({0.1, 0.0, 0.0})); },
                 Error::wrong_input_in_constructor),
          "c of the wrong length");
    check(
        raises([] { (void)aux_system(kNone, kNone, kNone, kNone, Tensor({{1.0}, {0.0}, {0.0}})); },
               Error::wrong_input_in_constructor),
        "E with the wrong number of rows");
    check(raises([] { (void)aux_system(kNone, Tensor({{1.0, 0.0, 0.0}})); },
                 Error::wrong_input_in_constructor),
          "C with the wrong number of columns");
    check(raises([] { (void)aux_system(kNone, kNone, Tensor({{0.0, 0.0}, {0.0, 0.0}})); },
                 Error::wrong_input_in_constructor),
          "D with the wrong number of columns");
    // the offsets and the feedthrough
    check(raises([] { (void)aux_system(kNone, kNone, kNone, Tensor({0.0})); },
                 Error::wrong_input_in_constructor),
          "k of the wrong length");
    check(raises([] { (void)aux_system(kNone, kNone, kNone, kNone, kNone, Tensor({{1.0}})); },
                 Error::wrong_input_in_constructor),
          "F with the wrong number of rows");
}

/// An offset as a column is the offset as a vector: the same runs.
void column_offset() {
    const LinearSysDT vec = aux_system(Tensor({0.1, 0.0}));
    const LinearSysDT col = aux_system(Tensor({{0.1}, {0.0}}));
    check(col.c()->ndim() == 1 && col.c()->shape()[0] == 2, "an offset column is a vector");
    const Tensor x0({{1.0, 1.0}});
    check(test::close(*vec.simulate(x0, 1.0).x(), *col.simulate(x0, 1.0).x(), 0.0), "the same run");
}

/// The signals of simulate: the valid forms give the same runs, any other shape is refused.
void signals() {
    const LinearSysDT sys = aux_system();
    const Tensor x0({{1.0, 1.0}, {0.5, -1.0}});
    // 1. inputs: one for all, a row per step, a row per step and run (11 time points)
    const Tensor u1({0.3});
    const Tensor rows = u1.expand_dims(0).broadcast_to(Shape{11, 1});
    const Tensor runs = rows.expand_dims(0).broadcast_to(Shape{2, 11, 1});
    const Tensor a = *sys.simulate(x0, 1.0, u1).x();
    check(test::close(a, *sys.simulate(x0, 1.0, rows).x(), 1e-12), "a row per step");
    check(test::close(a, *sys.simulate(x0, 1.0, runs).x(), 1e-12), "a row per step and run");
    // 2. a signal of any other shape
    check(raises([&] { (void)sys.simulate(x0, 1.0, Tensor::zeros({3, 11, 1})); },
                 Error::dimension_mismatch),
          "a signal for three runs");
    check(raises([&] { (void)sys.simulate(x0, 1.0, Tensor::zeros({7, 1})); },
                 Error::dimension_mismatch),
          "a signal of seven steps");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    constructor();
    column_offset();
    signals();
    return test::finish("linearSysDT refusals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
