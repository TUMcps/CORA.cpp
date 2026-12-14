// display - the layers of a neural network as a table, its graph, and its record
//
// The block names the numbers of layers, inputs and outputs; then the input x with its shape, a
// table of the layers as given (net.layers, activations as rows of their own): per layer its
// number, class, name and shapes (in → out; one shape for an activation; channels × height ×
// width for a convolution); a composite with each path's layers nested under
// it, numbered on from its own ("3.1", "3.2", ...), a path without layers as "identity", and its
// merge (add_3, concat_3) as a row of its own; then the output y. The table shows at most max_rows
// rows (DisplayOptions). The same record holds the edges of the graph (from, to; "identity" for an
// empty path) that graph draws in the terminal and print writes as Mermaid or DOT. The JSON object
// adds each dense layer's W and b. A network has no code: its layers are built by the ONNX front
// end or by training.
//
// Syntax:
//           std::string text = nn.display();
//           std::string text = nn.display(options);
//           std::string drawing = nn.graph();
//           std::string drawing = nn.graph(options);
//           std::cout << nn;
//           Record r = nn.record();
//
// Inputs:
//           nn - a neural network
//           options - the rows of the table and the width of the graph; optional, default:
//             display_options()
//
// Outputs:
//           text - the block "NeuralNetwork (3 layers, 2 inputs, 1 output):" and the table
//           drawing - the graph drawn in the terminal, or one line that names its Mermaid and DOT
//             forms
//           r - the class, the summary, the input, the layers, the output, the number of
//             parameters and the edges
//
// See also: cora/global/display.h, src/global/graph.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Names and shapes --------------------------------------------------------------------------------

/// The class of a layer from its name in snake case: "conv_transpose2d" is ConvTranspose2d,
/// "relu" ReLU.
std::string aux_class(const std::string &name) {
    static const std::map<std::string, std::string> exceptions = {{"relu", "ReLU"}};
    if (const auto found = exceptions.find(name); found != exceptions.end()) {
        return found->second;
    }
    std::string out;
    bool upper = true;
    for (const char ch : name) {
        out += ch == '_' ? "" : std::string(1, upper ? char(std::toupper(ch)) : ch);
        upper = ch == '_';
    }
    return out;
}

/// The sizes of a shape joined by "×": "3×32×32".
std::string aux_dims(const std::vector<int64_t> &shape) {
    std::string text;
    for (std::size_t k = 0; k < shape.size(); ++k) {
        text += (k > 0 ? "×" : "") + std::to_string(shape[k]);
    }
    return text;
}

/// The name of an aggregation in snake case: "add" or "concat".
std::string aux_aggregation(Aggregation aggregation) {
    return aggregation == Aggregation::add ? "add" : "concat";
}

/// The number of values of a shape.
int64_t aux_count(const std::vector<int64_t> &shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
}


// The rows and the edges --------------------------------------------------------------------------

/// The rows of the layers, the edges between them, and the node that owns each pair of the
/// network (for the sources of a graph read from ONNX).
struct Walk {
    std::vector<Record> rows;
    std::vector<Record> edges;
    std::vector<std::string> owner;
};

/// Where a layer stands: its number ("3.1"), its composite and its path (0: none, or the merge).
struct Place {
    std::string index;
    std::string parent;
    int64_t path = 0;
};

/// An edge of the graph from one node to another, with its label ("identity" or "").
Record aux_edge(const std::string &from, const std::string &to, const std::string &label = "") {
    return Record{.type = "Edge",
                  .fields = {{"from", from}, {"to", to}, {"label", label}},
                  .printable = false};
}

/// The row of a layer: its number, class, name and shape text ("16 → 8"); its input and output
/// shapes and where it stands, hidden.
Record aux_row(const Place &at, const std::string &cls, const std::string &name,
               const std::string &in, const std::string &out, const std::string &shape) {
    return Record{.type = "Layer",
                  .summary = cls,
                  .fields = {{"index", at.index},
                             {"class", cls},
                             {"name", name},
                             {"shape", shape, RecordField::shape},
                             {"inputs", in, RecordField::hidden},
                             {"outputs", out, RecordField::hidden},
                             {"parent", at.parent, RecordField::hidden},
                             {"path", at.path, RecordField::hidden}},
                  .printable = false};
}

/// The row of one layer of the list and the edges into it (aux_entry, passed in as it calls
/// aux_composite).
using Entry = std::string (*)(Walk &, const AnyLayer &, const Place &,
                              const std::vector<std::string> &, std::vector<int64_t> &);

/// The layers of a path of a composite, numbered on from `counter`; returns its last node (`before`
/// for an empty path).
std::string aux_path(Walk &w, const std::vector<AnyLayer> &path, const Place &at, int64_t &counter,
                     std::string before, std::vector<int64_t> &shape, Entry entry) {
    for (const AnyLayer &layer : path) {
        const Place place{at.index + "." + std::to_string(++counter), at.parent, at.path};
        before = entry(w, layer, place, {before}, shape);
    }
    return before;
}

/// A composite: its row, the layers of its paths under it, and its merge (add_3, concat_3) with
/// the shapes of the paths; returns the merge.
std::string aux_composite(Walk &w, const AnyLayer &layer, const Place &at,
                          const std::vector<std::string> &reads, std::vector<int64_t> &shape,
                          Entry entry) {
    const std::string name = "composite_" + at.index, in = aux_dims(shape);
    const std::string merge = aux_aggregation(layer.aggregation()) + "_" + at.index;
    const std::size_t row = w.rows.size();
    // the paths, each from the composite's input, its last node into the merge
    std::string merged;
    int64_t counter = 0;
    std::vector<Record> into;
    std::vector<int64_t> first;
    for (std::size_t p = 0; p < layer.paths().size(); ++p) {
        const std::vector<AnyLayer> &path = layer.paths()[p];
        std::vector<int64_t> path_shape = shape;
        const std::string last = aux_path(w, path, {at.index, name, int64_t(p) + 1}, counter,
                                          reads.front(), path_shape, entry);
        into.push_back(aux_edge(last, merge, path.empty() ? "identity" : ""));
        merged += (p > 0 ? ", " : "") + aux_dims(path_shape);
        first = p == 0 ? path_shape : first;
    }
    // the merge: an add has the shape of its paths, a concat joins their values
    shape = layer.aggregation() == Aggregation::add
                ? first
                : AnyLayer::pairs({layer}, aux_count(shape)).layers.back().shape(true);
    const std::string out = aux_dims(shape);
    w.rows.push_back(aux_row({at.index, name, 0}, aux_class(aux_aggregation(layer.aggregation())),
                             merge, merged, out, merged + " → " + out));
    w.edges.insert(w.edges.end(), into.begin(), into.end());
    // the composite's row before its paths, with its number of paths and its aggregation
    Record composite = aux_row(at, "Composite", name, in, out, in + " → " + out);
    composite.fields.push_back({"paths", int64_t(layer.paths().size()), RecordField::hidden});
    composite.fields.push_back(
        {"aggregation", aux_aggregation(layer.aggregation()), RecordField::hidden});
    w.rows.insert(w.rows.begin() + std::ptrdiff_t(row), std::move(composite));
    return merge;
}

/// One layer of the list: its row and the edges into it, its output shape in `shape`; returns the
/// node that gives its output (a composite's merge).
std::string aux_entry(Walk &w, const AnyLayer &layer, const Place &at,
                      const std::vector<std::string> &reads, std::vector<int64_t> &shape) {
    if (!layer.paths().empty()) {
        return aux_composite(w, layer, at, reads, shape, aux_entry);
    }
    // the shapes: a linear layer's own, an activation's input, a layer of steps its pairs' output
    const std::string name = layer.name() + "_" + at.index;
    const std::string in = aux_dims(layer.is_linear() ? layer.map().shape(false) : shape);
    shape = layer.is_linear() ? layer.map().shape(true)
            : layer.has_steps()
                ? AnyLayer::pairs({layer}, aux_count(shape)).layers.back().shape(true)
                : shape;
    const std::string out = aux_dims(shape);
    w.rows.push_back(aux_row(at, aux_class(layer.name()), name, in, out,
                             !layer.is_linear() && in == out ? in : in + " → " + out));
    // a dense layer's weights and bias, for JSON
    if (layer.is_linear() && layer.map().plan == nullptr) {
        w.rows.back().fields.push_back({"W", layer.map().W, RecordField::hidden});
        w.rows.back().fields.push_back({"b", layer.map().b, RecordField::hidden});
    }
    for (const std::string &from : reads) {
        w.edges.push_back(aux_edge(from, name));
    }
    return name;
}


// The whole list ----------------------------------------------------------------------------------

/// The nodes a top layer reads: the one before, or for a linear layer of a graph (read from ONNX)
/// the nodes of its source and its residuals.
std::vector<std::string> aux_top_reads(const Walk &w, const AnyLayer &layer,
                                       const std::string &before) {
    const Layer &map = layer.map();
    const int64_t pair = int64_t(w.owner.size());
    if (!layer.is_linear() ||
        ((map.source == kPrevious || map.source == pair - 1) && map.residuals.empty())) {
        return {before};
    }
    const auto node = [&w](int64_t source) {
        return source < 0 ? std::string("x") : w.owner[std::size_t(source)];
    };
    std::vector<std::string> reads = {map.source == kPrevious ? before : node(map.source)};
    for (const Residual &r : map.residuals) {
        reads.push_back(node(r.source));
    }
    return reads;
}

/// The pairs that a top layer adds, each owned by its node: an activation closes the open pair,
/// else adds one; a linear layer opens one; a layer of several steps adds its own.
void aux_own_pairs(Walk &w, const AnyLayer &layer, const std::string &node, int64_t n, bool &open) {
    if (!layer.is_linear() && !layer.has_steps() && open) {
        w.owner.back() = node;
        open = false;
        return;
    }
    const Block block = layer.has_steps() ? AnyLayer::pairs({layer}, n) : Block{};
    w.owner.insert(w.owner.end(), layer.has_steps() ? block.layers.size() : 1, node);
    open = layer.is_linear() ||
           (layer.has_steps() && block.activations.back() == Activation::identity);
}

/// The rows and edges of the network's list, from the input x to the output y.
Walk aux_walk(const NeuralNetwork &nn, std::vector<int64_t> &shape) {
    Walk w;
    std::string before = "x";
    bool open = false;
    for (std::size_t k = 0; k < nn.layers().size(); ++k) {
        const AnyLayer &layer = nn.layers()[k];
        const int64_t n = aux_count(shape);
        const std::vector<std::string> reads = aux_top_reads(w, layer, before);
        before = aux_entry(w, layer, {std::to_string(k + 1), "", 0}, reads, shape);
        aux_own_pairs(w, layer, before, n, open);
    }
    w.edges.push_back(aux_edge(w.owner.back(), "y"));
    return w;
}

/// The input or the output of the network: its name and shape.
Record aux_terminal(const std::string &type, const std::string &name,
                    const std::vector<int64_t> &shape) {
    return Record{.type = type,
                  .fields = {{"name", name}, {"shape", aux_dims(shape), RecordField::shape}},
                  .printable = false};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record NeuralNetwork::record() const {
    // check inputs
    InputChecks checks;

    // 1. the shape of the input: that of the first layer
    const AnyLayer &first = layers_.front();
    std::vector<int64_t> shape =
        first.is_linear() ? first.map().shape(false) : std::vector<int64_t>{input_dim()};
    const std::vector<int64_t> input = shape;
    // 2. the rows of the layers and the edges; the shape after the last layer
    Walk walk = aux_walk(*this, shape);

    // 3. result: the input, the layers, the output, the parameters of a dense network, the edges
    return Record{.type = "NeuralNetwork",
                  .summary = counted(int64_t(layers_.size()), "layer") + ", " +
                             counted(input_dim(), "input") + ", " + counted(output_dim(), "output"),
                  .fields = {{"inputs", std::vector<Record>{aux_terminal("Input", "x", input)},
                              RecordField::nodes},
                             {"layers", std::move(walk.rows), RecordField::nodes},
                             {"outputs", std::vector<Record>{aux_terminal("Output", "y", shape)},
                              RecordField::nodes},
                             {"parameters", is_dense() ? RecordValue(num_params()) : RecordValue()},
                             {"edges", std::move(walk.edges), RecordField::hidden}},
                  .printable = false};
}


std::string NeuralNetwork::display(const DisplayOptions &options) const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record, its JSON object with OutputFormat::json
    return output_format() == OutputFormat::json
               ? to_json(record())
               : cora::display(record(), terminal::style(terminal::Stream::out), options);
}

std::string NeuralNetwork::graph(const DisplayOptions &options) const {
    // check inputs
    InputChecks checks;

    // 1. the graph of the record, drawn in the style of standard output
    return cora::graph(record(), terminal::style(terminal::Stream::out), options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
