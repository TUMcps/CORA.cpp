// test_interval_display_matrix - the block, the JSON and the code of an interval matrix

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: matrixSet/@intervalMatrix/display.m
// CORA: matrixSet/@intervalMatrix/getPrintSetInfo.m
// PROPERTY: matrixSet/@intervalMatrix/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/interval_matrix_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    const Interval S =
        Interval::matrix(Tensor({{-1.0, 0.0}, {0.5, 1.0}}), Tensor({{1.0, 2.0}, {0.75, 1.0}}));
    check(display(S.record(), kPlain) == "Interval (2 × 2 matrix):\n"
                                         "│ inf  [ -1.0     0.0  ]\n"
                                         "│      [  0.5     1.0  ]\n"
                                         "│ sup  [  1.0     2.0  ]\n"
                                         "╰      [  0.75    1.0  ]",
          b + ": the block: " + display(S.record(), kPlain));
    // the JSON object, then the code in the three languages
    check(to_json(S) == "{\"kind\":\"object\",\"type\":\"Interval\",\"summary\":\"2 × 2 "
                        "matrix\",\"fields\":{\"inf\":[[-1,0],[0.5,1]],\"sup\":[[1,2],[0.75,1]]}}",
          b + ": the JSON: " + to_json(S));
    check(print(S, Format::python) ==
              "Interval.matrix(inf=[[-1.0, 0.0], [0.5, 1.0]], sup=[[1.0, 2.0], [0.75, 1.0]])",
          b + ": Python: " + print(S, Format::python));
    check(print(S, Format::cpp) == "Interval I = Interval::matrix(Tensor({{-1.0, 0.0}, {0.5, "
                                   "1.0}}), Tensor({{1.0, 2.0}, {0.75, 1.0}}));",
          b + ": C++: " + print(S, Format::cpp));
    // MATLAB, and a language that print does not know
    check(print(S, Format::matlab) == "I = interval([-1 0; 0.5 1], [1 2; 0.75 1]);",
          b + ": MATLAB: " + print(S, Format::matlab));
    check(test::raises([&] { (void)print(S.record(), code_format("java")); }, Error::wrong_value),
          b + ": a language print does not know");
    {
        // the statement that print writes, compiled: the same object, bit for bit
        Interval I =
            Interval::matrix(Tensor({{-1.0, 0.0}, {0.5, 1.0}}), Tensor({{1.0, 2.0}, {0.75, 1.0}}));
        check(to_json(I) == to_json(S), b + ": the C++ code builds it again");
    }
    // the stream prints the block; the same with the checks off
    std::ostringstream out;
    out << S;
    check(out.str() == display(S.record(), kPlain), b + ": the stream");
    const std::string on = S.display();
    ChecksScope off(false);
    check(S.display() == on, b + ": the same with the checks off");
}

/// Random interval matrices of 1 to 12 rows: the header names the size; the block shows both
/// bounds whole up to 10 rows, else 3 rows, the cut and 3 rows, with the shape.
void random_matrices(const std::string &b) {
    Rng rng(26);
    for (int64_t n = 1; n <= 12; ++n) {
        const Interval I = test::random_matrix(rng, n, 1.0);
        const std::string text = display(I.record(), kPlain);
        const std::string size = std::to_string(n) + " × " + std::to_string(n);
        check(header(I.record()) == "Interval (" + size + " matrix)", b + ": the header " + size);
        const auto lines = std::count(text.begin(), text.end(), '\n');
        check(lines == 2 * (n <= 10 ? n : 7), b + ": the rows of " + size + ": " + text);
        check((text.find("(" + size + ")") != std::string::npos) == (n > 10),
              b + ": the shape of a cut " + size);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_block_the_json_and_the_code(b);
        random_matrices(b);
    });
    return test::finish("interval display matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
