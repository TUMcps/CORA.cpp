// test_prob_zonotope_display - the block and the JSON of a probabilistic zonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "prob_zonotope_testing.h"
#include "testing.h"

#include <sstream>
#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block names the sizes and shows the means, the covariance and gamma; the stream prints it.
void display_known(const std::string &b) {
    const ProbZonotope P = test::example_prob_zonotope();
    const std::string text = display(P.record(), kPlain);
    check(text.starts_with("ProbZonotope (dimension 2, 2 generators):"), b + ": " + text);
    check(text.find("Sigma") != std::string::npos && text.find("gamma  2.0") != std::string::npos,
          b + ": the covariance and gamma");
    check(to_json(P).find("\"type\":\"ProbZonotope\"") != std::string::npos, b + ": the JSON");
    check(test::raises([&] { (void)print(P, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB form");
    check(print(P, Format::cpp).starts_with("ProbZonotope P = ProbZonotope::from_covariance("),
          b + ": C++: " + print(P, Format::cpp));
    {
        // the statement that print writes, compiled: Sigma = G G' rounds as the backend sums it
        ProbZonotope Q = ProbZonotope::from_covariance(
            Zonotope(Tensor({10.0, 0.0}), Tensor({{1.0, 0.0}, {-2.0, 1.0}})),
            Tensor({{1.7999999999999998, -1.08}, {-1.08, 1.7999999999999998}}), 2.0);
        check(test::close(Q.sigma(), P.sigma(), 1e-14) &&
                  test::close(Q.center(), P.center(), 0.0) && Q.gamma() == P.gamma(),
              b + ": the C++ code builds it again");
    }
    std::ostringstream out;
    out << P;
    check(out.str() == display(P.record(), kPlain), b + ": the stream");
}

/// display takes no input; the same with the checks off.
void checks_and_their_switch() {
    const ProbZonotope P = test::example_prob_zonotope();
    const std::string on = P.display();
    ChecksScope off(false);
    check(P.display() == on, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { display_known(b); });
    checks_and_their_switch();
    return test::finish("prob_zonotope display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
