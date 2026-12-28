// vnnlib - a VNN-LIB 1.0 or 2.0 property as input intervals and unions of output polytopes
//
//           unsafe: x in [lo_k, hi_k] and A_kj y <= b_kj for some polytope j of the case k
//
// A property is a list of cases; the property is violated if some input of a case maps into one of
// its polytopes. A 2.0 query may declare several networks: their inputs and outputs are stacked in
// the order of declaration, and the constraints that relate inputs are the relations of a case,
// sum_i a_i x_i + c <= 0. 1.0 allows intervals of inputs only. Inputs and outputs are indexed flat,
// in C order of their shapes. Strict comparisons count as the closed ones.
//
// Syntax:
//           VnnLibProperty P = parse_vnnlib(text);
//           VnnLibProperty P = parse_vnnlib(text, num_inputs, num_outputs);
//           VnnLibProperty P = vnnlib2cora(file);
//           std::vector<specification::Specification> S = P.specifications(k);
//
// Inputs:
//           text - the text of a VNN-LIB file
//           file - a .vnnlib file, any string
//           num_inputs - the number of inputs of the network; optional, default: as declared
//           num_outputs - the number of outputs of the network; optional, default: as declared
//           k - the number of a case
//
// Outputs:
//           P - the property: its version, cases and networks
//           S - one unsafe set per polytope of the case
//
// See also: cora/specification/specification.h
//
// References: none (the VNN-LIB standard, www.vnnlib.org)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cora::nn {

/// A polytope {y : A y <= b} of unsafe outputs.
struct VnnLibPolytope {
    /// The normals (k, m).
    Tensor A;
    /// The offsets (k).
    Tensor b;
};

/// A relation of inputs, sum_i a_i x_i + c <= 0.
struct VnnLibRelation {
    /// The coefficients a_i by the number i of the input, ascending.
    std::vector<std::pair<int64_t, double>> a;
    /// The constant c.
    double c = 0;
};

/// An interval of inputs and the unsafe outputs.
struct VnnLibCase {
    /// The lower bounds of the inputs (n); -inf where only a relation bounds an input.
    Tensor lo;
    /// The upper bounds (n).
    Tensor hi;
    /// The unsafe outputs: the union of these polytopes.
    std::vector<VnnLibPolytope> polytopes;
    /// The relations of the inputs.
    std::vector<VnnLibRelation> relations;
};

/// An input or output of a declared network.
struct VnnLibVariable {
    /// Its name.
    std::string name;
    /// Its shape.
    std::vector<int64_t> shape;
    /// Where it starts in the stacked inputs or outputs.
    int64_t offset = 0;
};

/// A network of a 2.0 query.
struct VnnLibNetwork {
    /// Its name.
    std::string name;
    /// Its inputs, in the order of declaration.
    std::vector<VnnLibVariable> inputs;
    /// Its outputs.
    std::vector<VnnLibVariable> outputs;
    /// The network it is equal to, or "".
    std::string equal_to;
    /// The network it is isomorphic to, or "".
    std::string isomorphic_to;
};

/// A VNN-LIB property.
struct VnnLibProperty {
    /// 1 or 2.
    int version = 1;
    /// The number of stacked inputs.
    int64_t num_inputs = 0;
    /// The number of stacked outputs.
    int64_t num_outputs = 0;
    /// The cases, in the order of the file.
    std::vector<VnnLibCase> cases;
    /// The networks of a 2.0 query; empty for 1.0.
    std::vector<VnnLibNetwork> networks;

    /// One unsafe set per polytope of the case k.
    std::vector<specification::Specification> specifications(int64_t k = 0) const;
};

/// The property of a VNN-LIB text.
VnnLibProperty parse_vnnlib(std::string_view text, std::optional<int64_t> num_inputs = std::nullopt,
                            std::optional<int64_t> num_outputs = std::nullopt);

/// The property of a .vnnlib file.
VnnLibProperty vnnlib2cora(const std::string &file);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
