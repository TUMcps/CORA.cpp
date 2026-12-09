// test_zonotope_matrix_norm - matrix zonotope norm: an upper bound of the norm of the set

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Victor Gassmann
// CORA: matrixSet/@matZonotope/norm.m
// PROPERTY: matrixSet/@matZonotope/norm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/matrix_zonotope_testing.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The norm of a set through ContSet::norm, which takes the type of a matrix norm.
Tensor set_norm(const ContSet &S, Tensor::Norm type) { return S.norm(type); }

/// |center| + rad of the example is [[2, 3], [4, 5]]: column sums 6 and 8, row sums 5 and 9, and
/// the square root of 4 + 9 + 16 + 25.
void norms_of_the_example(const std::string &b) {
    const Zonotope A = test::example();
    check(close(set_norm(A, Tensor::Norm::one).item(), 8.0), b + ": the 1-norm");
    check(close(set_norm(A, Tensor::Norm::inf).item(), 9.0), b + ": the Inf-norm");
    check(close(set_norm(A, Tensor::Norm::fro).item(), std::sqrt(54.0)),
          b + ": the Frobenius norm");
    check(close(set_norm(A, Tensor::Norm::fro).item(), A.interval().norm(Tensor::Norm::fro).item(),
                0),
          b + ": the norm of the interval enclosure of the set");
}

/// No member has a larger norm; a batch gives one bound per set.
void norm_bounds_the_members(const std::string &b) {
    Rng rng(15);
    const Zonotope A = test::random_set(rng, 3, 3, 0.8);
    for (const Tensor::Norm type : {Tensor::Norm::one, Tensor::Norm::inf, Tensor::Norm::fro}) {
        const double bound = set_norm(A, type).item();
        bool below = true;
        for (int trial = 0; trial < 40; ++trial) {
            below = below && test::member(A, test::coefficients(rng, 3)).matrix_norm(type).item() <=
                                 bound + 1e-12;
        }
        check(below, b + ": the members' norms are below the norm");
    }
    const Zonotope batch = test::batch_of(A, A);
    check(close(set_norm(batch, Tensor::Norm::fro).slice(0, 1, 2).squeeze(0),
                set_norm(A, Tensor::Norm::fro)),
          b + ": a batch");
}

/// The 2-norm is refused, as in CORA; with the checks off a valid norm is the same.
void checks_and_their_switch() {
    const Zonotope A = test::example();
    check(test::raises([&] { set_norm(A, Tensor::Norm::two); }, Error::wrong_value),
          "norm: the 2-norm");
    const double on = set_norm(A, Tensor::Norm::one).item();
    ChecksScope off(false);
    check(close(set_norm(A, Tensor::Norm::one).item(), on, 0),
          "norm: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend_and_lean([](const std::string &b) {
        norms_of_the_example(b);
        norm_bounds_the_members(b);
    });
    checks_and_their_switch();
    return test::finish("mat_zonotope norm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
