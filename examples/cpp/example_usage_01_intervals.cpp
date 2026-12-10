// example_usage_01_intervals - two intervals, their intersection, a figure and its TikZ export
//
// The usage snippet of the CORA++ paper, in C++: set up two intervals, intersect them with & (an
// Interval again), draw the three in one figure with a legend and axis labels, save it as SVG
// and export it as TikZ. The Python version of the snippet is the same example in Python.
//
// Syntax:
//           build/examples/cpp/example_usage_01_intervals
//
// Outputs:
//           intervals.svg (the figure) and intervals.tikz (a tikzpicture)
//
// See also: example_usage_01_intervals of the Python examples, example_plot_sets_01,
//           example_plot_tikz_01_group

// Authors:       Claude Sonnet 5.5
// Written:       10-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"

#include <cstdlib>
#include <iostream>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;


// ===========================================  MAIN  =========================================== //

int main() {
    // Sets ----------------------------------------------------------------------------------------

    // init sets
    Interval I1({1, 2}, {3, 4});
    Interval I2({2, 3}, {4, 5});

    // compute intersection
    Interval I3 = I1 & I2;


    // Figure --------------------------------------------------------------------------------------

    // visualize
    Figure fig;
    plot(fig, I1, {.label = "$I_1$"});
    plot(fig, I2, {.label = "$I_2$"});
    plot(fig, I3, {.label = "$I_3$"});
    fig.legend();
    fig.xlabel = "$x_{(1)}$";
    fig.ylabel = "$x_{(2)}$";
    fig.save("intervals.svg");


    // TikZ Export ---------------------------------------------------------------------------------

    // export to TikZ
    fig.save_tikz("intervals.tikz");


    // Check ---------------------------------------------------------------------------------------

    // check the snippet: the intersection of the boxes [1,3]x[2,4] and [2,4]x[3,5] is [2,3]x[3,4]
    if (!(I3.infimum().data() == std::vector<double>{2, 3}) ||
        !(I3.supremum().data() == std::vector<double>{3, 4})) {
        std::cerr << "unexpected intersection: " << I3 << "\n";
        return EXIT_FAILURE;
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
