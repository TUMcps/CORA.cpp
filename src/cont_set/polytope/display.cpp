// display - the text that describes a polytope, as CORA's polytope.display
//
// As far as they are held (a batch: only the shapes). CORA also lists the properties it has found
// out; here they are computed when asked for.
//
// Syntax:
//           std::string text = P.display();
//           std::cout << P;
//
// Inputs:
//           P - polytope
//
// Outputs:
//           text - its dimension, its vertices and its inequality and equality constraints
//
// See also: Zonotope display, src/global/format.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "global/format.h"

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The text of the vertices, or that they are not computed.
std::string aux_vertices_text(const Polytope &P) {
    if (!P.is_v_rep()) {
        return "- vertices: (not computed)\n";
    }
    return "- vertices (" + std::to_string(P.V().size(-2)) + "):\n" +
           format_matrix(P.V().matrix_transpose(), "    ");
}

/// The text of the constraints, or that they are not computed.
std::string aux_constraints_text(const Polytope &P) {
    if (!P.is_h_rep()) {
        return "- constraints: (not computed)\n";
    }
    const std::string rows = std::to_string(P.A().shape()[P.A().ndim() - 2]);
    const std::string rows_eq = std::to_string(P.Ae().shape()[P.Ae().ndim() - 2]);
    std::string text =
        "- inequality constraints A x <= b (" + rows + " rows):\n" + format_matrix(P.A(), "    ");
    text += format_matrix(P.b().expand_dims(-1), "    ");
    text += "- equality constraints Ae x = be (" + rows_eq + " rows):\n" +
            format_matrix(P.Ae(), "    ");
    text += format_matrix(P.be().expand_dims(-1), "    ");
    return text;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Polytope::display_impl() const {
    // 1. title
    std::string text = "polytope\n";
    // 2. dimension
    text += "- dimension: " + std::to_string(dim()) + "\n";
    // 3. vertices
    text += aux_vertices_text(*this);
    // 4. constraints
    text += aux_constraints_text(*this);
    // 5. the text
    return text;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
