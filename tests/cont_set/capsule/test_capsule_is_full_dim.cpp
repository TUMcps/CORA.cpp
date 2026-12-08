// test_capsule_is_full_dim - Capsule is_full_dim: a nonempty interior

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h" // IWYU pragma: keep
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A ball and a thick capsule have an interior; a segment and a point in R^2 have none; in R^1 a
/// segment of positive length is an interval (CORA's r > 0 says no).
void is_full_dim_known(const std::string &b) {
    check(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.1).is_full_dim(), b + ": r > 0");
    check(Capsule(vec({0.0, 0.0}), vec({0.0, 0.0}), 0.1).is_full_dim(), b + ": a ball");
    check(!Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.0).is_full_dim(), b + ": a segment in R^2");
    check(!Capsule(vec({0.0, 0.0})).is_full_dim(), b + ": a point in R^2");
    check(Capsule(vec({0.0}), vec({1.0}), 0.0).is_full_dim(), b + ": a segment in R^1");
    check(!Capsule(vec({0.0}), vec({0.0}), 0.0).is_full_dim(), b + ": a point in R^1");
    check(Capsule(vec({0.0}), vec({0.0}), 0.5).is_full_dim(), b + ": a ball in R^1");
    check(!Capsule::empty(2).is_full_dim() && !Capsule::empty(1).is_full_dim(),
          b + ": the empty capsule has no interior");
    check(Set(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.1))->is_full_dim(),
          b + ": through a Set");
}

/// A batch is full-dimensional if every member is.
void is_full_dim_batch(const std::string &b) {
    const Tensor c = Tensor::zeros({2, 2}), g = Tensor::ones({2, 2});
    check(Capsule(c, g, Tensor::from_data({0.1, 0.2}, {2})).is_full_dim(), b + ": every member");
    check(!Capsule(c, g, Tensor::from_data({0.1, 0.0}, {2})).is_full_dim(), b + ": one segment");
}

/// A negative tolerance is refused; with the checks off the answer is the same.
void checks_and_their_switch() {
    const Capsule C(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.1);
    check(test::raises([&] { C.is_full_dim(-1.0); }, Error::wrong_value),
          "is_full_dim: tol is nonnegative");
    ChecksScope off(false);
    check(C.is_full_dim(), "is_full_dim: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        is_full_dim_known(b);
        is_full_dim_batch(b);
    });
    checks_and_their_switch();
    return test::finish("capsule is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
