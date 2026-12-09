// example_zonotope_01 - a zonotope that is rotated and shrunk again and again
//
// Operators as in CORA: A * Z maps the zonotope, and std::cout << Z prints it. A plain plot(Z)
// takes the next color of CORA's order, so every copy has its own (blue, red, yellow, ...). The
// try/catch in main is for errors: a cora::Error that nothing catches ends the program without a
// word under MSVC and under GCC prints only "terminate called ..." and what(), which starts with
// the identifier of the error, "CORA:wrongValue: ...".
//
// Syntax:
//           build/examples/cpp/example_zonotope_01
//
// Outputs:
//           the matrix and the zonotope as text, and the figure as an SVG file
//
// See also: example_zonotope_01 of the Python examples, example_linear_reach_01_5dim

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   08-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"

#include <exception>
#include <iostream>


using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;


// ===========================================  MAIN  =========================================== //

int main() {
    // print an error with its identifier instead of ending without a message
    try {
        // Init ------------------------------------------------------------------------------------

        // init zonotope
        Zonotope Z(Tensor({-1, 0}), Tensor({{1, 0}, {0, 1}}) * 0.1);

        // init rotation matrix
        const double phi = 0.2; // radians
        Tensor A({{Tensor::cos(phi), Tensor::sin(phi)}, {-Tensor::sin(phi), Tensor::cos(phi)}});
        A = A * 0.975;

        // display
        std::cout << A;
        std::cout << Z;


        // Visualization ---------------------------------------------------------------------------

        for (int i = 0; i < 100; ++i) {
            plot(Z);
            Z = A * Z;
        }

        // save figure
        figure().title = "zonotope";
        figure().save("example_zonotope_01.svg");
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
