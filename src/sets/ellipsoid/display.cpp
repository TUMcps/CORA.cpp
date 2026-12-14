// display - the fields of an ellipsoid: its center, its shape matrix and its tolerance
//
// The center q (batch..., n), the shape matrix Q (batch..., n, n) and the tolerance tol of the
// object, as Ellipsoid(q, Q, tol) takes them; MATLAB's ellipsoid(Q, q, TOL) takes the shape matrix
// first. A batch has no MATLAB form.
//
// Syntax:
//           std::string text = E.display();
//           std::cout << E;
//           Record r = E.record();
//
// Inputs:
//           E - an ellipsoid
//
// Outputs:
//           text - the block "Ellipsoid (dimension 2):", the center, shape matrix, tolerance
//           r - the class, the summary and the fields q, Q and tol
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Tobias Ladner
// CORA: contSet/@ellipsoid/display.m
// CORA: contSet/@ellipsoid/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/ellipsoid/ellipsoid.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Ellipsoid::record_impl() const {
    // 1. a batch has no MATLAB form
    const bool batch = q_.ndim() > 1;
    // 2. result: center, shape matrix and tolerance; MATLAB takes the shape matrix first
    return Record{.type = "Ellipsoid",
                  .summary = "dimension " + std::to_string(dim()) + batch_text(q_.shape(), 1),
                  .fields = {{"q", q_}, {"Q", Q_}, {"tol", tol_}},
                  .matlab = batch ? "" : "ellipsoid",
                  .matlab_order = {"Q", "q", "tol"},
                  .variable = "E"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
