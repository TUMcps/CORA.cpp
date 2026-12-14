// test_zonotope_display - the block, the JSON and the code of a zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@zonotope/display.m
// CORA: contSet/@zonotope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The block, the JSON object and the code; the printed C++ statement builds the same object.
void the_block_the_json_and_the_code(const std::string &b) {
    const Zonotope S(Tensor({1.0 / 3.0, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}));
    check(display(S.record(), kPlain) == "Zonotope (dimension 2, 3 generators):\n"
                                         "│ center      [ 0.33333   0.0     ]\n"
                                         "│ generators  [ 1.0       0.0     ]\n"
                                         "│             [ 0.5       1.0     ]\n"
                                         "╰             [ 0.0       0.2     ]",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Zonotope\",\"summary\":\"dimension 2, 3 "
                        "generators\",\"fields\":{\"center\":[0.3333333333333333,0],\"generators\":"
                        "[[1,0],[0.5,1],[0,0.2]]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) == "Zonotope(center=[0.3333333333333333, 0.0], "
                                      "generators=[[1.0, 0.0], [0.5, 1.0], [0.0, 0.2]])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "Zonotope Z(Tensor({0.3333333333333333, 0.0}), Tensor({{1.0, "
                                   "0.0}, {0.5, 1.0}, {0.0, 0.2}}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "Z = zonotope([0.3333333333333333; 0], [1 0.5 0; 0 1 0.2]);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Zonotope Z(Tensor({0.3333333333333333, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}));
        check(to_json(Z) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// A zonotope of 200 dimensions shows the first and last 3 entries; a matrix zonotope and a batch
/// have no MATLAB form.
void large_matrix_and_batch(const std::string &b) {
    const Zonotope big(Tensor::zeros({200}) + 1.5, Tensor::ones({50, 200}) * 0.25);
    const std::string text = display(big.record(), kPlain);
    check(text.starts_with("Zonotope (dimension 200, 50 generators):\n"), b + ": the header");
    check(text.find("[ 1.5    1.5    1.5       …   1.5    1.5    1.5  ]  (200)") !=
              std::string::npos,
          b + ": the center cut: " + text);
    check(text.find("(50 × 200)") != std::string::npos && text.find("⋮") != std::string::npos,
          b + ": the generators cut");
    const Zonotope M = Zonotope::matrix(Tensor::eye(2), Tensor::ones({1, 2, 2}));
    check(header(M.record()) == "Zonotope (2 × 2 matrices, 1 generator)",
          b + ": a matrix zonotope");
    check(print(M, Format::python).starts_with("Zonotope.matrix(center="), b + ": its factory");
    check(test::raises([&] { (void)print(M, Format::matlab); }, Error::not_supported),
          b + ": no MATLAB form");
    const Zonotope batch(Tensor::zeros({3, 2}), Tensor::ones({3, 1, 2}));
    check(header(batch.record()) == "Zonotope (dimension 2, 1 generator, batch 3)",
          b + ": a batch");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        large_matrix_and_batch(b);
    });
    return test::finish("zonotope display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
