// test_prob_zonotope_enclose - the hull of a probabilistic zonotope over one time step

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/enclose.m
// PROPERTY: contSet/@probZonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stable dynamics map the covariance by e^{A r}; unstable ones keep it (CORA's choice of the
/// start or the end of the step).
void enclose_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const Tensor A({{-1.0, 0.0}, {0.0, -2.0}});
    const Tensor E = A.expm();
    const ProbZonotope R = P.enclose(A);
    check(close(R.sigma(), E.matmul(P.sigma()).matmul(E.matrix_transpose()), 1e-12),
          b + ": trace < 0: e^{Ar} Sigma e^{Ar}'");
    check(close(P.enclose(A * -1.0).sigma(), P.sigma(), 0), b + ": trace > 0: Sigma");
}

/// Stated property: the means of the hull contain the means at the start and at the end of the
/// step, e^{Ar} Z + Rtrans.
void enclose_property(const std::string &b) {
    Rng rng(61);
    for (int k = 0; k < 4; ++k) {
        const ProbZonotope P = test::random_prob_zonotope(rng, 2);
        std::vector<double> a(4);
        rng.normal(a.data(), a.size(), 0.5);
        const Tensor A = Tensor::from_data(a, {2, 2}), t = vec({0.3, -0.2});
        const Zonotope hull = P.enclose(A, t).mean();
        const Tensor V = P.mean().vertices();
        const Tensor W = V.matmul(A.expm().matrix_transpose()) + t;
        check(hull.contains(V, "exact", 1e-9).all() && hull.contains(W, "exact", 1e-9).all(),
              b + ": the start and the end");
    }
}

/// A non-square or mismatched Ar and an Rtrans of another dimension are refused; with the
/// checks off a valid call is the same.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    check(test::raises([&] { (void)P.enclose(Tensor({{1.0, 2.0}})); }, Error::dimension_mismatch),
          "Ar (1, 2)");
    check(test::raises([&] { (void)P.enclose(Tensor({{-1.0, 0.0}, {0.0, -1.0}}), vec({1.0})); },
                       Error::dimension_mismatch),
          "Rtrans (1)");
    const Tensor A({{-1.0, 0.0}, {0.0, -1.0}});
    const Tensor on = P.enclose(A).sigma();
    ChecksScope off(false);
    check(close(P.enclose(A).sigma(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        enclose_known(b);
        enclose_property(b);
    });
    checks_and_their_switch();
    return test::finish("prob_zonotope enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
