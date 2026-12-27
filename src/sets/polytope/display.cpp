// display - the fields of a polytope: its inequalities and equalities, or its vertices
//
// A polytope of halfspaces has the inequalities A x <= b, A (batch..., m, n) and b (batch..., m),
// and the equalities Ae x = be if it has any, as Polytope(A, b, Ae, be) and MATLAB's polytope(A, b,
// Ae, be) take them. A polytope of vertices has the vertices V (batch..., p, n), one per row, as
// Polytope(V) takes them; MATLAB's polytope(V) has them as columns. A batch has no MATLAB form.
//
// Syntax:
//           std::string text = P.display();
//           std::cout << P;
//           Record r = P.record();
//
// Inputs:
//           P - a polytope
//
// Outputs:
//           text - the block "Polytope (dimension 2, 4 inequalities):" and the fields
//           r - the class, the summary and the fields A, b, Ae and be, or V
//
// See also: ContSet::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/display.m
// CORA: contSet/@polytope/getPrintSetInfo.m
// CORA: matrixSet/@matPolytope/display.m
// CORA: matrixSet/@matPolytope/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Record Polytope::record_impl() const {
    // 1. a batch has no MATLAB form
    const std::string dimension = "dimension " + std::to_string(dim());
    const std::string matlab = A_.defined()    ? A_.ndim() > 2 ? "" : "polytope"
                               : V_.ndim() > 2 ? ""
                                               : "polytope";
    // 2. a matrix polytope: its vertex matrices
    if (elem_rank_ == 2) {
        const Tensor W = vertex_matrices();
        const std::vector<int64_t> shape = W.shape();
        return Record{.type = "Polytope",
                      .summary = dims_text({shape.end() - 2, shape.end()}) + " matrices, " +
                                 counted(V_.size(-2), "vertex", "vertices") + batch_text(shape, 3),
                      .fields = {{"V", W, RecordField::positional}},
                      .factory = "matrix",
                      .variable = "P"};
    }
    // 3. a polytope of vertices: the vertices, as columns in MATLAB
    if (!A_.defined()) {
        return Record{.type = "Polytope",
                      .summary = dimension + ", " + counted(V_.size(-2), "vertex", "vertices") +
                                 batch_text(V_.shape(), 2),
                      .fields = {{"V", V_, RecordField::transposed | RecordField::positional}},
                      .matlab = matlab,
                      .variable = "P"};
    }
    // 4. result: the inequalities, the equalities if any
    const int64_t k = Ae_.defined() && Ae_.ndim() >= 2 ? Ae_.size(-2) : 0;
    return Record{.type = "Polytope",
                  .summary = dimension + ", " + counted(A_.size(-2), "inequality", "inequalities") +
                             (k > 0 ? ", " + counted(k, "equality", "equalities") : "") +
                             batch_text(A_.shape(), 2),
                  .fields = {{"A", A_},
                             {"b", b_, RecordField::beside},
                             {"Ae", k > 0 ? RecordValue(Ae_) : RecordValue()},
                             {"be", k > 0 ? RecordValue(be_) : RecordValue(), RecordField::beside}},
                  .matlab = matlab,
                  .variable = "P"};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
