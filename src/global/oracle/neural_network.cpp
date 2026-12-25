// neural_network - the oracle's layers and networks on a zonotope (CORALean)
//
// See also: lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/taylm.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/global/error.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::nn;

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Whether the kind is one of CORA.cpp's activations with a line of its own (nnLayer.relaxation's).
bool aux_is_line(const std::string &kind) {
    for (const char *line :
         {"exp", "reciprocal", "cube", "inverse", "softplus", "root", "invSqrt"}) {
        if (kind == line) {
            return true;
        }
    }
    return false;
}

// The depths of the line of `kind` (nnLayer.relaxation's k and p, unused at nearest).
void aux_depths(const std::string &kind, std::vector<Operand> &args) {
    if (kind == "exp" || kind == "softplus" || kind == "invSqrt" || kind == "sin" ||
        kind == "cos" || kind == "sigmoid" || kind == "tanh") {
        args.push_back({"k", int64_t(30)});
    }
    if (aux_is_line(kind)) {
        args.push_back({"p", int64_t(60)});
    }
}

// A vector as CORA's column (n, 1) on the wire.
Tensor aux_column(const cora::Tensor &t) { return Tensor(t.reshape({t.numel(), 1})); }

// A list of numbers on the wire, a column.
CORA_FROM_NUMBERS Tensor aux_list(const std::vector<double> &v) {
    return Tensor(cora::Tensor::from_data(v, {int64_t(v.size()), 1}));
}

// A list of integers on the wire.
Json aux_ints(const std::vector<int64_t> &v) {
    Json a = Json::array();
    for (const int64_t x : v) {
        a.push(x);
    }
    return a;
}

// A linear layer of CORA.cpp's port: its kind, a tensor of its weights' dtype, its fields.
NnLayer aux_port_layer(const std::string &kind, const cora::Tensor &weights, Json fields) {
    NnLayer layer;
    layer.kind = kind;
    layer.W = weights;
    layer.geometry = std::move(fields);
    return layer;
}

// A layer in wire form, and the dtype of its weights ("" for a layer without).
Json aux_layer(const NnLayer &layer, std::string &dtype) {
    Json j = Json::object();
    j.set("kind", layer.kind);
    if (layer.kind == "linear") {
        const Tensor W(layer.W), b(layer.b);
        dtype = W.dtype();
        j.set("W", W.to_json()).set("b", b.to_json());
    } else if (layer.kind == "leakyRelu") {
        j.set("alpha", Tensor::encode(layer.alpha));
    } else if (layer.kind == "poly") {
        const Tensor C(layer.W), d(layer.b);
        dtype = C.dtype();
        j.set("coeffs", C.to_json()).set("d", d.to_json());
    } else if (layer.kind == "sigmoid" || layer.kind == "tanh") {
        j.set("k", int64_t(layer.k));
    } else if (aux_is_line(layer.kind)) {
        // the depths of exp's reduction and of the log and root iterations (unused at nearest)
        if (layer.kind == "exp" || layer.kind == "softplus" || layer.kind == "invSqrt") {
            j.set("k", int64_t(30));
        }
        j.set("p", int64_t(60));
    } else if (layer.kind == "conv" || layer.kind == "convTranspose") {
        // the geometry, then the kernel and the bias
        const Tensor K(layer.W), b(layer.b);
        dtype = K.dtype();
        j = layer.geometry;
        j.set("kind", layer.kind).set("kernel", K.to_json()).set("b", b.to_json());
    } else if (layer.kind == "elementwiseAffine" || layer.kind == "batchNorm" ||
               layer.kind == "avgPool" || layer.kind == "lipLinear") {
        // the fields as the factory wrote them, the weights' dtype from the first one
        if (layer.W.defined()) {
            dtype = Tensor(layer.W).dtype();
        }
        j = layer.geometry;
        j.set("kind", layer.kind);
    } else if (layer.kind != "relu" && layer.kind != "sign" && layer.kind != "floor" &&
               layer.kind != "square") {
        CORA_FAIL(Error::wrong_value, "the layer kind '" + layer.kind + "' is unknown");
    }
    // the order of evaluate_taylm: one number for all neurons, else one per neuron
    if (layer.order.size() == 1) {
        j.set("order", int64_t(layer.order[0]));
    } else if (!layer.order.empty()) {
        Json orders = Json::array();
        for (const int k : layer.order) {
            orders.push(int64_t(k));
        }
        j.set("order", std::move(orders));
    }
    return j;
}

// The oracle's reply for the layer on the polynomial zonotope.
Reply aux_poly_reply(const NnLayer &layer, const PolyZonotope &P) {
    std::string dtype;
    const Json j = aux_layer(layer, dtype);
    return ask("nnLayer.evaluatePolyZonotope",
               {{"layer", Wire(j, dtype)}, {"P", P}, {"errorForm", std::string("GI")}});
}

// A convolution or its transpose, whose image (channels, height, width) is the field `image`.
NnLayer aux_conv(const std::string &kind, const cora::Tensor &kernel, const cora::Tensor &bias,
                 const std::string &image, const std::vector<int64_t> &size,
                 const Conv2dOptions &spec) {
    NnLayer layer;
    layer.kind = kind;
    const std::vector<int64_t> &s = kernel.shape();
    layer.W = kernel.reshape({s[0], s[1] * s[2] * s[3]});
    layer.b = bias.reshape({bias.numel(), 1});
    // the geometry as lists of integers
    const auto ints = [](const auto &v) {
        Json a = Json::array();
        for (const int64_t x : v) {
            a.push(x);
        }
        return a;
    };
    layer.geometry = Json::object();
    layer.geometry.set("kshape", ints(std::vector<int64_t>{s[2], s[3]}))
        .set(image, ints(size))
        .set("stride", ints(spec.stride))
        .set("dilation", ints(spec.dilation))
        .set("pads", ints(spec.pads))
        .set("groups", spec.groups);
    return layer;
}

// A graph layer in wire form, and the dtype of its weights; at a point it has no error to place.
Json aux_graph_layer(const NnGraphLayer &layer, std::string &dtype, bool point) {
    const Tensor W(layer.W);
    dtype = W.dtype();
    Json j = Json::object();
    j.set("W", W.to_json()).set("b", aux_column(layer.b).to_json());
    if (layer.source != NnGraphLayer::kPrevious) {
        j.set("source", layer.source);
    }
    // each residual's source, and its map unless the identity
    if (!layer.residuals.empty()) {
        Json residuals = Json::array();
        for (const NnGraphResidual &r : layer.residuals) {
            Json e = Json::object();
            e.set("source", r.source);
            if (r.R.defined()) {
                e.set("R", Tensor(r.R).to_json());
            }
            residuals.push(e);
        }
        j.set("residuals", residuals);
    }
    j.set("activation", layer.activation);
    if (point) {
        return j;
    }
    j.set("slots", layer.slots);
    // a product's line takes CORA.cpp's square root (the precision of nnLayer.productLine)
    if (layer.activation == "product") {
        j.set("p", int64_t(60));
    }
    return j;
}

// The layers of a graph network on the wire.
Wire aux_graph(const std::vector<NnGraphLayer> &layers, bool point = false) {
    std::string dtype;
    Json list = Json::array();
    for (const NnGraphLayer &layer : layers) {
        list.push(aux_graph_layer(layer, dtype, point));
    }
    return {list, dtype};
}

// The name of an activation on the wire of the forms and passes.
std::string aux_activation_name(Activation a) {
    switch (a) {
    case Activation::identity:
        return "identity";
    case Activation::relu:
        return "relu";
    case Activation::sigmoid:
        return "sigmoid";
    case Activation::tanh:
        return "tanh";
    default:
        CORA_FAIL(Error::not_supported, "the forms and passes take identity, relu, sigmoid "
                                        "and tanh activations");
    }
}

// A layer's source and residuals (map R, the identity without one) on the wire.
void aux_skips(const NeuralNetwork &nn, std::size_t k, Json &j) {
    j.set("source", nn.source(k));
    const auto &skips = nn.pairs().layers[k].residuals;
    if (skips.empty()) {
        return;
    }
    Json residuals = Json::array();
    for (const auto &r : skips) {
        Json e = Json::object();
        e.set("source", int64_t(r.source));
        if (r.map) {
            e.set("R", Tensor(r.map->dense()).to_json());
        }
        residuals.push(e);
    }
    j.set("residuals", residuals);
}

// A chain as the wire's list {W, b, activation} and the dtype; a graph also names its skips.
Json aux_chain(const NeuralNetwork &nn, std::string &dtype, bool graph = false) {
    if (!nn.is_chain() && !graph) {
        CORA_FAIL(Error::not_supported, "the forms and passes take a chain of linear layers");
    }
    Json list = Json::array();
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        const Tensor W(nn.pairs().layers[k].dense());
        dtype = W.dtype();
        Json j = Json::object();
        j.set("W", W.to_json())
            .set("b", aux_column(nn.pairs().layers[k].b).to_json())
            .set("activation", aux_activation_name(nn.pairs().activations[k]));
        if (!nn.is_chain()) {
            aux_skips(nn, k, j);
        }
        list.push(std::move(j));
    }
    return list;
}

// The rows of each polytope: all but those of an infinite b, which fill up the shorter polytopes.
std::vector<std::vector<int64_t>> aux_real_rows(const NnProperty &property) {
    const int64_t P = property.b.shape()[0], K = property.b.shape()[1];
    const std::vector<double> b = property.b.data();
    std::vector<std::vector<int64_t>> rows(static_cast<std::size_t>(P));
    for (int64_t j = 0; j < P * K; ++j) {
        if (std::isfinite(b[std::size_t(j)])) {
            rows[std::size_t(j / K)].push_back(j % K);
        }
    }
    return rows;
}

// The network and the property as the verify ops take them; own_rows: each polytope's rows alone.
std::vector<Operand> aux_problem(const NeuralNetwork &nn, const NnProperty &property,
                                 std::string &dtype, bool own_rows = false) {
    const Json chain = aux_chain(nn, dtype, true);
    const int64_t P = property.A.shape()[0], K = property.A.shape()[1];
    const int64_t m = property.A.shape()[2];
    // the rows one after the other
    std::vector<int64_t> counts, flat;
    for (const std::vector<int64_t> &rows : aux_real_rows(property)) {
        for (const int64_t k : rows) {
            flat.push_back(int64_t(counts.size()) * K + k);
        }
        counts.push_back(int64_t(rows.size()));
    }
    if (own_rows && int64_t(flat.size()) < P * K) {
        return {{"layers", Wire(chain, dtype)},
                {"lo", Tensor(property.lo)},
                {"hi", Tensor(property.hi)},
                {"A", Tensor(property.A.reshape({P * K, m}).take(flat, 0))},
                {"b", aux_column(property.b.reshape({P * K}).take(flat, 0))},
                {"K", counts},
                {"cases", property.poly_case}};
    }
    return {{"layers", Wire(chain, dtype)}, {"lo", Tensor(property.lo)},
            {"hi", Tensor(property.hi)},    {"A", Tensor(property.A.reshape({P * K, m}))},
            {"b", aux_column(property.b)},  {"K", K},
            {"cases", property.poly_case}};
}


// Guides on the wire ------------------------------------------------------------------------------

// relu-bab's guides, an object per search.
CORA_FROM_NUMBERS Json aux_relu_guides(const std::vector<nn::NnReluBabGuide> &guides,
                                       const NnProperty &property) {
    const std::vector<std::vector<int64_t>> real = aux_real_rows(property);
    const auto column = [](const std::vector<double> &v) {
        return Tensor(cora::Tensor::from_data(v, {int64_t(v.size()), 1})).to_json();
    };
    // each search's order of the splits, slopes and nodes
    Json list = Json::array();
    for (const nn::NnReluBabGuide &g : guides) {
        Json order = Json::array(), nodes = Json::array();
        // the neurons {l, i} and the nodes
        for (const auto &neuron : g.order) {
            Json q = Json::array();
            q.push(Json(double(neuron[0])));
            q.push(Json(double(neuron[1])));
            order.push(q);
        }
        for (const nn::NnReluBabGuide::Node &n : g.nodes) {
            Json path = Json::array(), rows = Json::array();
            for (const bool side : n.path) {
                path.push(Json(side));
            }
            for (const int64_t k : real[std::size_t(g.polytope)]) {
                rows.push(column(n.rows[std::size_t(k)]));
            }
            nodes.push(Json::object().set("path", path).set("rows", rows));
        }
        list.push(Json::object()
                      .set("case", Json(double(g.box_case)))
                      .set("polytope", Json(double(g.polytope)))
                      .set("order", order)
                      .set("slopes", column(g.slopes))
                      .set("nodes", nodes));
    }
    return list;
}

// A zonotope of center c and generators G (columns) on the wire, without an error interval.
Json aux_zonotope(const cora::Tensor &c, const cora::Tensor &G) {
    return Json::object().set("c", aux_column(c).to_json()).set("G", Tensor(G).to_json());
}

// The gradients of the reply and the slopes of its layers (undefined for none).
NnZonoGrad aux_zono_grad(const Reply &r) {
    NnZonoGrad out{r.get<Interval>("gc"), r.get<Interval>("gG"), {}};
    for (const std::optional<Tensor> &m : r.get<std::vector<std::optional<Tensor>>>("slopes")) {
        out.slopes.push_back(m ? m->gather() : cora::Tensor());
    }
    return out;
}

// Adam's powers beta^1 .. beta^steps as a column, by the C library's pow as CORA.cpp takes them.
Wire aux_powers(double beta, int64_t steps) {
    std::vector<double> powers(static_cast<std::size_t>(steps));
    for (std::size_t s = 0; s < powers.size(); ++s) {
        powers[s] = std::pow(beta, double(s + 1));
    }
    return aux_list(powers);
}

// The options of the check's bounding and of the limited generators, where CORA.cpp reads them.
void aux_bounding_options(const NnVerifyOptions &o, std::vector<Operand> &args) {
    if (o.bounding_method != "conzonotope" || o.backward_bound) {
        const int64_t steps = o.bounding_method == "zonotope-alpha" ? o.alpha_iterations : 0;
        args.insert(args.end(), {{"bounding_method", o.bounding_method},
                                 {"backward_bound", o.backward_bound},
                                 {"alpha_method", o.alpha_method},
                                 {"alpha_iterations", o.alpha_iterations},
                                 {"alpha_step_size", o.alpha_step_size},
                                 {"alpha_patience", o.alpha_patience},
                                 {"beta1_pow", aux_powers(0.9, steps)},
                                 {"beta2_pow", aux_powers(0.999, steps)},
                                 {"adam_floor", numerics::kAdamEpsilon}});
    }
    if (std::isfinite(o.num_init_gens)) {
        args.push_back({"num_init_gens", int64_t(o.num_init_gens)});
    }
    if (std::isfinite(o.num_approx_err)) {
        args.push_back({"num_approx_err", int64_t(o.num_approx_err)});
        args.push_back({"approx_error_order", o.approx_error_order});
    }
}

// A count of the wire: the integer, or "inf".
Wire aux_count(double n) {
    if (std::isinf(n)) {
        return Wire(std::string("inf"));
    }
    return Wire(static_cast<int64_t>(n));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The layers --------------------------------------------------------------------------------------

NnLayer NnLayer::linear(const cora::Tensor &W, const cora::Tensor &b) {
    NnLayer layer;
    layer.kind = "linear";
    layer.W = W;
    layer.b = b.ndim() == 1 ? b.expand_dims(-1) : b; // the wire takes CORA's column (n, 1)
    return layer;
}

// the activations, which have no weights
NnLayer NnLayer::relu() {
    NnLayer layer;
    layer.kind = "relu";
    return layer;
}

NnLayer NnLayer::leaky_relu(double alpha) {
    NnLayer layer;
    layer.kind = "leakyRelu";
    layer.alpha = alpha;
    return layer;
}

// the two that take the depth of the exponential's reduction, left at its default
NnLayer NnLayer::sigmoid() {
    NnLayer layer;
    layer.kind = "sigmoid";
    return layer;
}

NnLayer NnLayer::tanh() {
    NnLayer layer;
    layer.kind = "tanh";
    return layer;
}

// the two lines of NeuralNetwork::verify without a CORA layer
NnLayer NnLayer::sign() {
    NnLayer layer;
    layer.kind = "sign";
    return layer;
}

NnLayer NnLayer::floor() {
    NnLayer layer;
    layer.kind = "floor";
    return layer;
}

NnLayer NnLayer::square() {
    NnLayer layer;
    layer.kind = "square";
    return layer;
}

// a convolution: the kernel as a matrix (out, C / groups * kh * kw) and its geometry
NnLayer NnLayer::conv(const cora::Tensor &kernel, const cora::Tensor &bias,
                      const std::vector<int64_t> &input, const Conv2dOptions &spec) {
    return aux_conv("conv", kernel, bias, "input", input, spec);
}

// the transpose of ONNX's Conv, by the geometry of that Conv
NnLayer NnLayer::conv_transpose(const cora::Tensor &kernel, const cora::Tensor &bias,
                                const std::vector<int64_t> &output, const Conv2dOptions &spec) {
    return aux_conv("convTranspose", kernel, bias, "output", output, spec);
}

// an activation with a line of its own: no weights, the line's depths on the wire
NnLayer NnLayer::line(const std::string &kind) {
    if (!aux_is_line(kind)) {
        CORA_FAIL(Error::wrong_value, "'" + kind + "' is not an activation with a line");
    }
    NnLayer layer;
    layer.kind = kind;
    return layer;
}

// the fit of order k given: its coefficients and its errors
NnLayer NnLayer::poly(const cora::Tensor &coeffs, const cora::Tensor &d) {
    NnLayer layer;
    layer.kind = "poly";
    layer.W = coeffs;
    layer.b = d;
    return layer;
}


// The linear layers of the port -------------------------------------------------------------------

// each a kind, the tensor whose dtype the weights have, and its fields on the wire
NnLayer NnLayer::elementwise_affine(const cora::Tensor &scale, const cora::Tensor &offset) {
    return aux_port_layer("elementwiseAffine", scale,
                          Json::object()
                              .set("scale", aux_column(scale).to_json())
                              .set("offset", aux_column(offset).to_json()));
}

NnLayer NnLayer::batch_norm(const cora::Tensor &scale, const cora::Tensor &offset,
                            const cora::Tensor &mean, const cora::Tensor &var,
                            const std::vector<int64_t> &input, double epsilon) {
    // the depth of the root's iteration is unused at nearest
    return aux_port_layer("batchNorm", scale,
                          Json::object()
                              .set("scale", aux_column(scale).to_json())
                              .set("offset", aux_column(offset).to_json())
                              .set("mean", aux_column(mean).to_json())
                              .set("var", aux_column(var).to_json())
                              .set("epsilon", Tensor::encode(epsilon))
                              .set("input", aux_ints(input))
                              .set("p", int64_t(60)));
}

NnLayer NnLayer::avg_pool(const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
                          const std::array<int64_t, 2> &stride,
                          const std::array<int64_t, 4> &pads) {
    // an empty stride is the pool's, as CORA.cpp's
    const std::array<int64_t, 2> step = stride[0] > 0 ? stride : pool;
    return aux_port_layer("avgPool", cora::Tensor(),
                          Json::object()
                              .set("pool", aux_ints({pool[0], pool[1]}))
                              .set("input", aux_ints(input))
                              .set("stride", aux_ints({step[0], step[1]}))
                              .set("pads", aux_ints({pads[0], pads[1], pads[2], pads[3]})));
}

NnLayer NnLayer::lip_linear(const cora::Tensor &W, const cora::Tensor &b, double lambda) {
    return aux_port_layer("lipLinear", W,
                          Json::object()
                              .set("W", Tensor(W).to_json())
                              .set("b", aux_column(b).to_json())
                              .set("lambda", Tensor::encode(lambda)));
}


// The lines ---------------------------------------------------------------------------------------

// one line per interval, with the method and the depths its kind takes
NnLine relaxation(const std::string &kind, const cora::Tensor &l, const cora::Tensor &u,
                  const cora::Tensor &alpha, const std::string &method) {
    std::vector<Operand> args{{"kind", kind}, {"l", Tensor(l)}, {"u", Tensor(u)}};
    if (alpha.defined()) {
        args.push_back({"alpha", Tensor(alpha)});
    }
    if (!method.empty()) {
        args.push_back({"method", method});
    }
    aux_depths(kind, args);
    const Reply r = ask("nnLayer.relaxation", args);
    return {r.get<Tensor>("slope"), r.get<Tensor>("offset"), r.get<Tensor>("error")};
}

// the product line of the pairs (a_i, b_i), and the interval enclosure of a softmax's sums
NnLine product_line(const cora::Tensor &c, const cora::Tensor &G, const cora::Tensor &dr) {
    // the zonotope of the two halves, the root's Newton steps and the interval center's radii
    std::vector<Operand> args{{"Z", Zonotope(c, G)}, {"p", int64_t(60)}};
    if (dr.defined()) {
        args.push_back({"dr", Tensor(dr)});
    }
    const Reply r = ask("nnLayer.productLine", args);
    return {r.get<Tensor>("slope"), r.get<Tensor>("offset"), r.get<Tensor>("error")};
}

NnPlanes product_planes(const cora::Tensor &c, const cora::Tensor &G, const cora::Tensor &dr,
                        const cora::Tensor &l, const cora::Tensor &u, const cora::Tensor &mix,
                        const cora::Tensor &side, bool up) {
    // the zonotope and the root's steps as product_line
    std::vector<Operand> args{
        {"Z", Zonotope(c, G)}, {"p", int64_t(60)},     {"l", Tensor(l)}, {"u", Tensor(u)},
        {"mix", Tensor(mix)},  {"side", Tensor(side)}, {"up", up}};
    if (dr.defined()) {
        args.push_back({"dr", Tensor(dr)});
    }
    const Reply r = ask("nnLayer.productPlanes", args);
    return {r.get<Tensor>("slopeA"), r.get<Tensor>("slopeB"), r.get<Tensor>("offset")};
}

std::pair<Tensor, Tensor> product_backward(const cora::Tensor &c, const cora::Tensor &G,
                                           const cora::Tensor &dr, const cora::Tensor &l,
                                           const cora::Tensor &u, const cora::Tensor &Lambda,
                                           const cora::Tensor &mix, const cora::Tensor &side) {
    // the zonotope and the root's steps as product_line, the constant zero
    std::vector<Operand> args{
        {"Z", Zonotope(c, G)},      {"p", int64_t(60)},
        {"l", Tensor(l)},           {"u", Tensor(u)},
        {"Lambda", Tensor(Lambda)}, {"c", Tensor(c.zeros_like({Lambda.shape()[0], 1}))}};
    if (dr.defined()) {
        args.push_back({"dr", Tensor(dr)});
    }
    if (mix.defined()) {
        args.push_back({"mix", Tensor(mix)});
        args.push_back({"side", Tensor(side)});
    }
    const Reply r = ask("nnLayer.productBackward", args);
    return {r.get<Tensor>("Lambda"), r.get<Tensor>("c")};
}

NnSoftmaxLine softmax_upper_line(const cora::Tensor &W, const cora::Tensor &b,
                                 const cora::Tensor &l, const cora::Tensor &u,
                                 const cora::Tensor &ld, const cora::Tensor &ud) {
    // the depths of exp and log are unused at nearest
    const Reply r = ask("nnLayer.softmaxUpperLine", {{"W", Tensor(W)},
                                                     {"b", Tensor(b)},
                                                     {"l", Tensor(l)},
                                                     {"u", Tensor(u)},
                                                     {"ld", Tensor(ld)},
                                                     {"ud", Tensor(ud)},
                                                     {"k", int64_t(30)},
                                                     {"p", int64_t(60)}});
    return {r.get<std::vector<bool>>("exists"), r.get<Tensor>("offset"), r.get<Tensor>("scale"),
            r.get<Tensor>("e")};
}

std::pair<Tensor, Tensor> poly_error(const std::string &activation, const cora::Tensor &coeffs,
                                     const cora::Tensor &l, const cora::Tensor &u, int64_t cells) {
    // the depth of exp is unused at nearest
    const Reply r = ask("nnLayer.polyError", {{"activation", activation},
                                              {"coeffs", Tensor(coeffs)},
                                              {"l", Tensor(l)},
                                              {"u", Tensor(u)},
                                              {"cells", cells},
                                              {"k", int64_t(30)}});
    return {r.get<Tensor>("coeffs"), r.get<Tensor>("d")};
}

std::pair<Tensor, Tensor> softmax_sum_bounds(const cora::Tensor &W, const cora::Tensor &b,
                                             const cora::Tensor &l, const cora::Tensor &u) {
    const Reply r = ask("nnLayer.softmaxSumBounds", {{"W", Tensor(W)},
                                                     {"b", Tensor(b)},
                                                     {"l", Tensor(l)},
                                                     {"u", Tensor(u)},
                                                     {"k", int64_t(30)}});
    return {r.get<Tensor>("inf"), r.get<Tensor>("sup")};
}


// CROWN's backward bound --------------------------------------------------------------------------

CrownLayer CrownLayer::linear(const cora::Tensor &W, const cora::Tensor &b) {
    CrownLayer layer;
    layer.kind = "linear";
    layer.W = W;
    layer.b = b.ndim() == 1 ? b.expand_dims(-1) : b;
    return layer;
}

// a ReLU at its interval, with the slopes of its crossing neurons if given
CrownLayer CrownLayer::relu(const cora::Tensor &l, const cora::Tensor &u,
                            const cora::Tensor &alpha) {
    CrownLayer layer;
    layer.kind = "relu";
    // the intervals and the slopes as columns (n, 1)
    const auto column = [](const cora::Tensor &t) { return t.reshape({t.numel(), 1}); };
    layer.l = column(l);
    layer.u = column(u);
    if (alpha.defined()) {
        layer.alpha = column(alpha);
    }
    return layer;
}

Tensor backward_bound(const std::vector<CrownLayer> &layers, const cora::Tensor &x,
                      const cora::Tensor &r, const cora::Tensor &C) {
    // the layers in wire form, the dtype of the first weights
    std::string dtype;
    Json list = Json::array();
    for (const CrownLayer &layer : layers) {
        Json j = Json::object();
        j.set("kind", layer.kind);
        if (layer.kind == "linear") {
            const Tensor W(layer.W), b(layer.b);
            dtype = W.dtype();
            j.set("W", W.to_json()).set("b", b.to_json());
        } else {
            // a ReLU: its interval and its slopes
            j.set("l", Tensor(layer.l).to_json()).set("u", Tensor(layer.u).to_json());
            if (layer.alpha.defined()) {
                j.set("alpha", Tensor(layer.alpha).to_json());
            }
        }
        list.push(j);
    }
    const Reply reply =
        ask("neuralNetwork.backwardBound",
            {{"layers", Wire(list, dtype)}, {"x", Tensor(x)}, {"r", Tensor(r)}, {"C", Tensor(C)}});
    return reply.get<Tensor>("lower");
}


// The evaluations ---------------------------------------------------------------------------------

Json layers_json(const std::vector<NnLayer> &layers, std::string &dtype) {
    Json list = Json::array();
    for (const NnLayer &layer : layers) {
        list.push(aux_layer(layer, dtype));
    }
    return list;
}

// one layer on the zonotope, the regression error only when one is asked for
Zonotope evaluate_layer(const NnLayer &layer, const Zonotope &Z, const std::string &poly_method,
                        const std::string &regression_error) {
    std::string dtype;
    const Json j = aux_layer(layer, dtype);
    std::vector<Operand> args{{"layer", Wire(j, dtype)}, {"Z", Z}, {"poly_method", poly_method}};
    if (!regression_error.empty()) {
        args.push_back({"regression_error", regression_error});
    }
    return ask("nnLayer.evaluateZonotope", args).get<Zonotope>("Z");
}

// the layer "poly" on the polynomial zonotope, its errors as independent generators
PolyZonotope evaluate_layer(const NnLayer &layer, const PolyZonotope &P) {
    return aux_poly_reply(layer, P).get<PolyZonotope>("P");
}

// the range of the inputs, the same for every kind of activation
std::pair<cora::Tensor, cora::Tensor> input_range(const PolyZonotope &P) {
    const Reply r = aux_poly_reply(NnLayer::relu(), P);
    return {r.get<Tensor>("l").gather(), r.get<Tensor>("u").gather()};
}

// the layers in order on the zonotope
Zonotope evaluate_network(const std::vector<NnLayer> &layers, const Zonotope &Z,
                          const std::string &poly_method, const std::string &regression_error) {
    std::string dtype;
    const Json list = layers_json(layers, dtype);
    std::vector<Operand> args{
        {"layers", Wire(list, dtype)}, {"Z", Z}, {"poly_method", poly_method}};
    if (!regression_error.empty()) {
        args.push_back({"regression_error", regression_error});
    }
    return ask("neuralNetwork.evaluate", args).get<Zonotope>("Z");
}

// the polynomial zonotope through the layers, the errors in the box or in independent generators
NnPolyResult evaluate_network_poly(const std::vector<NnLayer> &layers, const cora::Tensor &c,
                                   const cora::Tensor &G, const cora::Tensor &GI,
                                   const std::string &poly_method, const std::string &error_form,
                                   const std::string &regression_error) {
    // the layers and the set in wire form
    std::string dtype;
    const Json list = layers_json(layers, dtype);
    Json P = Json::object();
    P.set("c", Tensor(c).to_json()).set("G", Tensor(G).to_json()).set("GI", Tensor(GI).to_json());
    std::vector<Operand> args{{"layers", Wire(list, dtype)},
                              {"P", Wire(P, dtype)},
                              {"poly_method", poly_method},
                              {"errorForm", error_form}};
    if (!regression_error.empty()) {
        args.push_back({"regression_error", regression_error});
    }
    const Reply r = ask("neuralNetwork.evaluate", args);
    const Reply out = r.member("P");
    return {out.get<Tensor>("c").gather(), out.get<Tensor>("G").gather(),
            out.get<Tensor>("GI").gather()};
}

// the layers on the Taylor models, the regression error only when one is asked for
std::vector<Taylm> nn_evaluate_taylm(const std::vector<NnLayer> &layers,
                                     const std::vector<Taylm> &x, const std::string &poly_method,
                                     const std::string &regression_error) {
    std::string dtype;
    const Json list = layers_json(layers, dtype);
    Json models = Json::array();
    for (const Taylm &t : x) {
        models.push(t.to_json());
    }
    std::vector<Operand> args{{"layers", Wire(list, dtype)},
                              {"x", Wire(models, lean::dtype())},
                              {"poly_method", poly_method}};
    if (!regression_error.empty()) {
        args.push_back({"regression_error", regression_error});
    }
    std::vector<Taylm> out;
    for (const Reply &T : ask("neuralNetwork.evaluateTaylm", args).list("Y")) {
        out.push_back(Taylm::from_model(T));
    }
    return out;
}


// The graph networks ------------------------------------------------------------------------------

// the graph network on the zonotope, the last output with its error interval
Zonotope evaluate_graph(const std::vector<NnGraphLayer> &layers, const Zonotope &Z) {
    return ask("neuralNetwork.evaluateGraph", {{"layers", aux_graph(layers)}, {"Z", Z}})
        .get<Zonotope>("Z");
}


// The networks at a point -------------------------------------------------------------------------

// the outputs at the point as an interval
Interval evaluate_point(const std::vector<NnGraphLayer> &layers, const cora::Tensor &x) {
    return ask("neuralNetwork.evaluatePoint",
               {{"layers", aux_graph(layers, true)}, {"x", aux_column(x)}})
        .get<Interval>("Y");
}

// the box checked by one zonotope of its moved inputs
bool root_check(const std::vector<NnGraphLayer> &layers, const cora::Tensor &lo,
                const cora::Tensor &hi, const cora::Tensor &A, const cora::Tensor &b, int64_t K,
                double margin) {
    return ask("neuralNetwork.rootCheck", {{"layers", aux_graph(layers)},
                                           {"lo", Tensor(lo)},
                                           {"hi", Tensor(hi)},
                                           {"A", Tensor(A)},
                                           {"b", Tensor(b)},
                                           {"K", K},
                                           {"verified_margin", margin}})
        .get<bool>("verified");
}

// the check of a point: its box and its output's polytope
bool is_counterexample(const std::vector<NnGraphLayer> &layers, const cora::Tensor &x,
                       const cora::Tensor &lo, const cora::Tensor &hi, const cora::Tensor &A,
                       const cora::Tensor &b, int64_t K, const std::vector<int64_t> &cases) {
    return ask("neuralNetwork.isCounterexample", {{"layers", aux_graph(layers, true)},
                                                  {"x", aux_column(x)},
                                                  {"lo", Tensor(lo)},
                                                  {"hi", Tensor(hi)},
                                                  {"A", Tensor(A)},
                                                  {"b", Tensor(b)},
                                                  {"K", K},
                                                  {"cases", cases}})
        .get<bool>("value");
}

// the verdict from the steps' answers
NnAnswer combine_verdicts(const std::vector<NnGraphLayer> &layers, const std::vector<NnStep> &steps,
                          const cora::Tensor &lo, const cora::Tensor &hi, const cora::Tensor &A,
                          const cora::Tensor &b, int64_t K, const std::vector<int64_t> &cases) {
    // an answer, with its point where it has one
    const auto answer = [](const NnAnswer &a) {
        Json out = Json::object();
        out.set("status", a.status);
        if (a.status == "sat") {
            out.set("x", aux_column(a.x).to_json());
        }
        return out;
    };
    // the steps in their order, a step in chunks with the cases of each
    Json sent = Json::array();
    for (const NnStep &step : steps) {
        if (!step.chunked) {
            sent.push(answer(step.answer));
            continue;
        }
        Json chunks = Json::array();
        for (const auto &[held, said] : step.chunks) {
            Json numbers = Json::array();
            for (const int64_t k : held) {
                numbers.push(k);
            }
            chunks.push(answer(said).set("cases", numbers));
        }
        sent.push(Json::object().set("chunks", chunks));
    }
    const Reply r = ask("neuralNetwork.combineVerdicts", {{"layers", aux_graph(layers, true)},
                                                          {"steps", Wire(sent, Tensor(lo).dtype())},
                                                          {"lo", Tensor(lo)},
                                                          {"hi", Tensor(hi)},
                                                          {"A", Tensor(A)},
                                                          {"b", Tensor(b)},
                                                          {"K", K},
                                                          {"cases", cases}});
    // the verdict, with the point that was checked
    NnAnswer out{r.get<std::string>("status")};
    if (out.status == "sat") {
        out.x = r.get<Tensor>("x").gather();
    }
    return out;
}

// the boxes of the bounds and of the search, and the chunks
NnCases verify_cases(const cora::Tensor &lo, const cora::Tensor &hi, int64_t K,
                     const std::vector<int64_t> &cases, int64_t max_rows) {
    const Reply r = ask("neuralNetwork.verifyCases", {{"lo", Tensor(lo)},
                                                      {"hi", Tensor(hi)},
                                                      {"K", K},
                                                      {"cases", cases},
                                                      {"max_rows", max_rows}});
    return {r.get<Tensor>("lo"), r.get<Tensor>("hi"), r.get<Tensor>("search_lo"),
            r.get<Tensor>("search_hi"), r.get<std::vector<std::vector<int64_t>>>("chunks")};
}


// The forms ---------------------------------------------------------------------------------------

Tensor merge_buckets(const std::string &kind) {
    return ask("nnLayer.mergeBuckets", {{"kind", kind}}).get<Tensor>("buckets");
}

Tensor group_sort(const cora::Tensor &x, int64_t group) {
    return ask("nnLayer.groupSort", {{"groupSize", group}, {"x", aux_column(x)}}).get<Tensor>("y");
}

Zonotope generator_reduction(const Zonotope &Z, int64_t max_gens) {
    return ask("nnLayer.generatorReduction", {{"maxGens", max_gens}, {"Z", Z}}).get<Zonotope>("Z");
}

// the layers as linear layers, each followed by its activation unless the identity
std::vector<NnDense> normal_form(const NeuralNetwork &nn) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    Json list = Json::array();
    for (const Json &layer : chain.items) {
        Json j = Json::object();
        j.set("kind", "linear").set("W", layer.at("W")).set("b", layer.at("b"));
        list.push(std::move(j));
        if (layer.at("activation").text != "identity") {
            list.push(Json::object().set("kind", layer.at("activation")));
        }
    }
    const Reply r =
        ask("neuralNetwork.normalForm", {{"layers", Wire(list, dtype)}, {"n", nn.input_dim()}});
    // an activation names the layer before it
    std::vector<NnDense> out;
    for (const Reply &layer : r.list("layers")) {
        const std::string kind = layer.get<std::string>("kind");
        if (kind == "linear") {
            out.push_back({layer.get<Interval>("W"), layer.get<Interval>("b"), "identity"});
        } else if (!out.empty()) {
            out.back().activation = kind;
        }
    }
    return out;
}


// The passes of a ReLU chain ----------------------------------------------------------------------

// the bounds as the wire's {l, u} columns or null, and back as vectors
std::vector<NnBounds> propagate_bounds(const NeuralNetwork &nn, const std::vector<NnBounds> &bounds,
                                       int64_t i) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    // a layer without bounds is null on the wire
    Json list = Json::array();
    for (const NnBounds &b : bounds) {
        if (!b.l.defined()) {
            list.push(Json());
            continue;
        }
        list.push(
            Json::object().set("l", aux_column(b.l).to_json()).set("u", aux_column(b.u).to_json()));
    }
    const Reply r = ask("neuralNetwork.propagateBounds",
                        {{"layers", Wire(chain, dtype)}, {"bounds", Wire(list, dtype)}, {"i", i}});
    // a null reply is a layer without bounds (undefined tensors)
    std::vector<NnBounds> out;
    for (const Reply &b : r.list("bounds")) {
        if (b.is_null()) {
            out.push_back({});
            continue;
        }
        const cora::Tensor l = b.get<Tensor>("l").gather(), u = b.get<Tensor>("u").gather();
        out.push_back({l.reshape({l.numel()}), u.reshape({u.numel()})});
    }
    return out;
}

// the gradient's bounds over an interval, each an interval of the oracle
std::pair<Interval, Interval> backprop_interval(const NeuralNetwork &nn, const cora::Tensor &l,
                                                const cora::Tensor &u, const cora::Tensor &gl,
                                                const cora::Tensor &gu) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    const Reply r = ask("neuralNetwork.backpropIntervalBatch", {{"layers", Wire(chain, dtype)},
                                                                {"l", aux_column(l)},
                                                                {"u", aux_column(u)},
                                                                {"gl", aux_column(gl)},
                                                                {"gu", aux_column(gu)}});
    return {r.get<Interval>("gl"), r.get<Interval>("gu")};
}

// the gradient and the Jacobian at a point
Interval backprop(const NeuralNetwork &nn, const cora::Tensor &x, const cora::Tensor &g) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.backprop",
               {{"layers", Wire(chain, dtype)}, {"x", aux_column(x)}, {"g", aux_column(g)}})
        .get<Interval>("g");
}

Interval sensitivity(const NeuralNetwork &nn, const cora::Tensor &x) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.sensitivity", {{"layers", Wire(chain, dtype)}, {"x", aux_column(x)}})
        .get<Interval>("J");
}


// The zonotope batch's gradients ------------------------------------------------------------------


NnZonoGrad backprop_zonotope_batch(const NeuralNetwork &nn, const cora::Tensor &c,
                                   const cora::Tensor &G, const cora::Tensor &grad_c,
                                   const cora::Tensor &grad_gen) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return aux_zono_grad(
        ask("neuralNetwork.backpropZonotopeBatch", {{"layers", Wire(chain, dtype)},
                                                    {"Z", Wire(aux_zonotope(c, G), dtype)},
                                                    {"gc", aux_column(grad_c)},
                                                    {"gG", Tensor(grad_gen)}}));
}

// a linear layer reads no set, a ReLU its input set's bounds
NnZonoGrad backprop_zonotope_batch_layer(const NnLayer &layer, const cora::Tensor &c,
                                         const cora::Tensor &G, const cora::Tensor &grad_c,
                                         const cora::Tensor &grad_gen) {
    std::string dtype = lean::dtype();
    const Json j = aux_layer(layer, dtype);
    std::vector<Operand> args{
        {"layer", Wire(j, dtype)}, {"gc", aux_column(grad_c)}, {"gG", Tensor(grad_gen)}};
    if (layer.kind != "linear") {
        args.push_back({"Z", Wire(aux_zonotope(c, G), dtype)});
    }
    const Reply r = ask("nnLayer.backpropZonotopeBatch", args);
    if (layer.kind == "linear") {
        return {r.get<Interval>("gc"), r.get<Interval>("gG"), {}};
    }
    return aux_zono_grad(r);
}


// The attack and the structure --------------------------------------------------------------------

Interval compute_fgsm_attack(const NeuralNetwork &nn, const cora::Tensor &x, const cora::Tensor &t,
                             double epsilon) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.computeFGSMAttack", {{"layers", Wire(chain, dtype)},
                                                   {"x", aux_column(x)},
                                                   {"t", aux_column(t)},
                                                   {"epsilon", epsilon}})
        .get<Interval>("z");
}

// the order of the method, the point only for the sensitivity
std::vector<int64_t> input_neuron_order(const NeuralNetwork &nn, const std::string &method,
                                        const cora::Tensor &x,
                                        const std::vector<int64_t> &input_size) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    std::vector<Operand> args{{"layers", Wire(chain, dtype)}, {"method", method}};
    if (method == "sensitivity") {
        args.push_back({"x", aux_column(x)});
    }
    if (!input_size.empty()) {
        args.push_back({"inputSize", input_size});
    }
    return ask("neuralNetwork.getInputNeuronOrder", args).get<std::vector<int64_t>>("order");
}

// the counts of the structure, plain integers
std::vector<int64_t> num_neurons(const NeuralNetwork &nn) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.getNumNeurons", {{"layers", Wire(chain, dtype)}})
        .get<std::vector<int64_t>>("numNeurons");
}

int64_t num_params(const NeuralNetwork &nn) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.getNumParams", {{"layers", Wire(chain, dtype)}})
        .get<int64_t>("numParams");
}

std::vector<int64_t> refinable_layers(const NeuralNetwork &nn) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.getRefinableLayers", {{"layers", Wire(chain, dtype)}})
        .get<std::vector<int64_t>>("layers");
}

// the orders given per layer, none when empty
std::vector<std::vector<int64_t>> order_pattern(const NeuralNetwork &nn,
                                                const std::vector<std::vector<int64_t>> &orders) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    std::vector<Operand> args{{"layers", Wire(chain, dtype)}};
    if (!orders.empty()) {
        args.push_back({"orders", orders});
    }
    return ask("neuralNetwork.getOrderPattern", args)
        .get<std::vector<std::vector<int64_t>>>("pattern");
}

// a layer without an activation is null on the wire, (0, 0) here
ZonoBatchCount prepare_zono_batch_eval(const NeuralNetwork &nn, double num_init_gens,
                                       double num_approx_err) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    const Reply r =
        ask("neuralNetwork.prepareForZonoBatchEval", {{"layers", Wire(chain, dtype)},
                                                      {"numInitGens", aux_count(num_init_gens)},
                                                      {"numApproxErr", aux_count(num_approx_err)}});
    ZonoBatchCount out{r.get<int64_t>("numGen"), {}};
    for (const std::vector<int64_t> &e :
         r.get<std::vector<std::vector<int64_t>>>("approxErrGens")) {
        out.errors.emplace_back(e.empty() ? 0 : e[0], e.empty() ? 0 : e[1]);
    }
    return out;
}


// The weights and the orders ----------------------------------------------------------------------

// the chain read at the current dtype, sent at the cast's: the reply's entries are of that dtype
std::vector<std::pair<cora::Tensor, cora::Tensor>> cast_weights(const NeuralNetwork &nn,
                                                                const std::string &dtype) {
    std::string chain_dtype;
    const Json chain = aux_chain(nn, chain_dtype);
    // one (W, b) per layer of the reply
    std::vector<std::pair<cora::Tensor, cora::Tensor>> out;
    for (const Reply &layer :
         ask("neuralNetwork.castWeights", {{"layers", Wire(chain, dtype)}}).list("layers")) {
        out.emplace_back(layer.get<Tensor>("W").gather(), layer.get<Tensor>("b").gather());
    }
    return out;
}

// the pattern of the refinable layers, every order 1
std::vector<std::vector<int64_t>> reset_approx_order(const NeuralNetwork &nn) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    return ask("neuralNetwork.resetApproxOrder", {{"layers", Wire(chain, dtype)}})
        .get<std::vector<std::vector<int64_t>>>("pattern");
}

// the heuristic per layer as lists of exact scalars, null for a layer without
std::vector<std::vector<int64_t>> refine(const NeuralNetwork &nn,
                                         const std::vector<std::vector<int64_t>> &orders,
                                         const std::vector<std::vector<double>> &heuristic,
                                         const std::string &type, const std::string &kind,
                                         int64_t max_order, double gamma) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    Json heu = Json::array();
    for (const std::vector<double> &h : heuristic) {
        if (h.empty()) {
            heu.push(Json());
            continue;
        }
        Json values = Json::array();
        for (const double v : h) {
            values.push(Tensor::encode(v));
        }
        heu.push(std::move(values));
    }
    // the options, the orders only if given
    std::vector<Operand> args{
        {"layers", Wire(chain, dtype)}, {"heuristic", Wire(heu, dtype)}, {"type", type},
        {"heuristicKind", kind},        {"maxOrder", max_order},         {"gamma", gamma}};
    if (!orders.empty()) {
        args.push_back({"orders", orders});
    }
    return ask("neuralNetwork.refine", args).get<std::vector<std::vector<int64_t>>>("orders");
}


// The weights on given units ----------------------------------------------------------------------

// the sizes given, then the units of the sizes drawn and of every layer
NnRandom generate_random(const std::array<int64_t, 4> &sizes, const std::vector<double> &size_draws,
                         const std::vector<std::pair<cora::Tensor, cora::Tensor>> &draws) {
    Json layers = Json::array();
    for (const auto &[W, b] : draws) {
        layers.push(Json::object().set("W", Tensor(W).to_json()).set("b", aux_column(b).to_json()));
    }
    const std::string dtype = lean::dtype();
    std::vector<Operand> args{{"inputs", sizes[0]},
                              {"outputs", sizes[1]},
                              {"layers", sizes[2]},
                              {"hidden", sizes[3]},
                              {"draws", Wire(layers, dtype)}};
    if (!size_draws.empty()) {
        // the units of the sizes as a column of exact scalars
        Json data = Json::array();
        for (const double u : size_draws) {
            data.push(Tensor::encode(u));
        }
        Json column = Json::object();
        column.set("rows", int64_t(size_draws.size())).set("cols", int64_t(1)).set("data", data);
        args.push_back({"sizeDraws", Wire(column, dtype)});
    }
    // the sizes of the reply, then each layer's intervals
    const Reply r = ask("neuralNetwork.generateRandom", args);
    NnRandom out;
    out.sizes = {r.get<int64_t>("inputs"), r.get<int64_t>("outputs"), r.get<int64_t>("layers"),
                 r.get<int64_t>("hidden")};
    for (const Reply &layer : r.list("network")) {
        out.layers.emplace_back(layer.get<Interval>("W"), layer.get<Interval>("b"));
    }
    return out;
}

// a layer drawn again has an interval of weights, a layer kept its own matrix
std::vector<std::optional<Interval>>
init_weights(const NeuralNetwork &nn, const std::string &method, const std::vector<int64_t> &which,
             const std::vector<cora::Tensor> &draws, bool normals) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    Json units = Json::array();
    for (const cora::Tensor &u : draws) {
        units.push(aux_column(u).to_json());
    }
    std::vector<Operand> args{{"layers", Wire(chain, dtype)},
                              {"method", method},
                              {normals ? "normals" : "draws", Wire(units, dtype)}};
    if (!which.empty()) {
        args.push_back({"which", which});
    }
    // the layers drawn again by `which`, in the order of the reply
    std::vector<std::optional<Interval>> out;
    const std::vector<Reply> replies = ask("neuralNetwork.initWeights", args).list("layers");
    for (std::size_t k = 0; k < replies.size(); ++k) {
        const bool drawn =
            which.empty() || std::find(which.begin(), which.end(), int64_t(k)) != which.end();
        out.push_back(drawn ? std::optional<Interval>(replies[k].get<Interval>("W"))
                            : std::nullopt);
    }
    return out;
}


// The explanation and the reduction ---------------------------------------------------------------

// the network in the kinds of evaluate: each dense layer, then its activation
std::vector<int64_t> explain(const NeuralNetwork &nn, const cora::Tensor &x, int64_t label,
                             double epsilon, const std::vector<int64_t> &feat_order,
                             const std::vector<int64_t> &input_size, double output_threshold) {
    std::vector<NnLayer> layers;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        layers.push_back(NnLayer::linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b));
        const Activation a = nn.pairs().activations[k];
        if (a == Activation::relu) {
            layers.push_back(NnLayer::relu());
        }
        if (a == Activation::sigmoid) {
            layers.push_back(NnLayer::sigmoid());
        }
        if (a == Activation::tanh) {
            layers.push_back(NnLayer::tanh());
        }
    }
    // the point, the label, the radius and the order; the image size only if given
    std::string dtype;
    const Json list = layers_json(layers, dtype);
    std::vector<Operand> args{{"layers", Wire(list, dtype)},
                              {"x", aux_column(x)},
                              {"label", label},
                              {"epsilon", epsilon},
                              {"featOrder", feat_order},
                              {"outputThreshold", output_threshold}};
    if (!input_size.empty()) {
        args.push_back({"inputSize", input_size});
    }
    return ask("neuralNetwork.explain", args).get<std::vector<int64_t>>("freed");
}

// the reduced layers, their intervals, the merged neurons, the rates and the set
NnReduced compute_reduced_network(const NeuralNetwork &nn, const cora::sets::Zonotope &Z,
                                  const std::vector<double> &bucket_tol,
                                  const std::vector<double> &rate, int64_t min_searches) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    const auto values = [](const std::vector<double> &v) {
        Json a = Json::array();
        for (const double x : v) {
            a.push(Tensor::encode(x));
        }
        return a;
    };
    std::vector<Operand> args{
        {"layers", Wire(chain, dtype)}, {"Z", Zonotope(Z)}, {"minSearches", min_searches}};
    if (!bucket_tol.empty()) {
        args.push_back({"bucketTol", Wire(values(bucket_tol), dtype)});
    }
    if (!rate.empty()) {
        args.push_back({"reductionRate", Wire(values(rate), dtype)});
    }
    // the merged neurons, the rates and the set, then the layers and their intervals
    const Reply r = ask("neuralNetwork.computeReducedNetwork", args);
    NnReduced out{{},
                  {},
                  r.get<std::vector<std::vector<int64_t>>>("merged"),
                  r.get<Tensor>("reductionRate").gather(),
                  r.get<Zonotope>("Z")};
    for (const Reply &layer : r.list("layers")) {
        out.layers.emplace_back(layer.get<Tensor>("W").gather(), layer.get<Tensor>("b").gather());
    }
    for (const Reply &d : r.list("d")) {
        out.d.push_back(d.is_null()
                            ? std::nullopt
                            : std::optional<std::pair<cora::Tensor, cora::Tensor>>(
                                  {d.get<Tensor>("c").gather(), d.get<Tensor>("r").gather()}));
    }
    return out;
}

// the generators as columns (n, m), the constraints A (p, m) and b (p)
NnConZono evaluate_con_zonotope(const NeuralNetwork &nn, const cora::Tensor &c,
                                const cora::Tensor &G) {
    std::string dtype;
    const Json chain = aux_chain(nn, dtype);
    const Reply r = ask("neuralNetwork.evaluateConZonotope",
                        {{"layers", Wire(chain, dtype)}, {"c", aux_column(c)}, {"G", Tensor(G)}});
    if (r.get<bool>("empty")) {
        return {true, {}, {}, {}, {}};
    }
    return {false, r.get<Tensor>("c").gather(), r.get<Tensor>("G").gather(),
            r.get<Tensor>("A").gather(), r.get<Tensor>("b").gather()};
}


// The regions of a ReLU polynomial ----------------------------------------------------------------

// the regions between the outer two, each polynomial a column of the reply
std::vector<RegionPoly> find_region_polys(double tol, int64_t order, double l_max, double u_max,
                                          int64_t cells) {
    const Reply r = ask("nnLayer.findRegionPolys", {{"activation", "relu"},
                                                    {"tol", tol},
                                                    {"order", order},
                                                    {"lMax", l_max},
                                                    {"uMax", u_max},
                                                    {"cells", cells}});
    std::vector<RegionPoly> out;
    for (const Reply &g : r.list("regions")) {
        out.push_back({g.get<double>("l"), g.get<double>("u"), g.get<Tensor>("p").gather().data(),
                       g.get<double>("d")});
    }
    return out;
}

// per batch and open set the choices, each a list of numbers
Json aux_choices(const std::vector<std::vector<std::vector<std::vector<int64_t>>>> &batches) {
    Json out = Json::array();
    for (const auto &batch : batches) {
        Json b = Json::array();
        for (const auto &set : batch) {
            Json t = Json::array();
            for (const auto &choice : set) {
                Json c = Json::array();
                for (const int64_t v : choice) {
                    c.push(Json(double(v)));
                }
                t.push(c);
            }
            b.push(t);
        }
        out.push(b);
    }
    return out;
}

// a column per ReLU layer
Json aux_columns_of(const std::vector<std::vector<double>> &layers) {
    Json a = Json::array();
    for (const auto &l : layers) {
        a.push(aux_list(l).to_json());
    }
    return a;
}

// the guides of verifyCrownBab: per search its case, polytope and nodes
Json aux_guides(const std::vector<nn::NnVerifyGuide> &guides) {
    Json list = Json::array();
    for (const nn::NnVerifyGuide &g : guides) {
        Json e = Json::object();
        e.set("case", Json(double(g.box_case)));
        if (g.polytope >= 0) {
            e.set("polytope", Json(double(g.polytope)));
        }
        // the nodes: affine-bab's multipliers, or crown-bab's slopes and multipliers per row
        Json nodes = Json::array();
        if (g.affine) {
            e.set("affine", Json(true));
            for (std::size_t i = 0; i < g.p.size(); ++i) {
                Json node = Json::object();
                node.set("evaluated", Json(bool(g.evaluated[i])));
                node.set("p", aux_list(g.p[i]).to_json());
                node.set("q", aux_list(g.q[i]).to_json());
                nodes.push(node);
            }
        }
        for (std::size_t i = 0; i < g.alpha.size(); ++i) {
            Json node = Json::array();
            for (std::size_t k = 0; k < g.alpha[i].size(); ++k) {
                Json row = Json::object();
                row.set("alpha", aux_columns_of(g.alpha[i][k]));
                row.set("beta", aux_columns_of(g.beta[i][k]));
                node.push(row);
            }
            nodes.push(node);
        }
        e.set("nodes", nodes);
        list.push(e);
    }
    return list;
}

// the bounds of the ReLU layers' inputs of an interval: before and after CROWN's rounds, enclosed
nn::NnLayerBounds aux_layer_bounds(const Reply &box) {
    nn::NnLayerBounds b;
    b.box_case = box.get<int64_t>("case");
    for (const Reply &layer : box.list("record_bounds")) {
        b.zonotope_l.push_back(layer.get<Tensor>("l").gather().squeeze(-1));
        b.zonotope_u.push_back(layer.get<Tensor>("u").gather().squeeze(-1));
    }
    for (const Reply &layer : box.list("layer_bounds")) {
        b.l.push_back(layer.get<Tensor>("l").gather().squeeze(-1));
        b.u.push_back(layer.get<Tensor>("u").gather().squeeze(-1));
    }
    for (const Reply &layer : box.list("enclosed_bounds")) {
        b.enclosed_l.push_back(layer.get<Tensor>("l").gather().squeeze(-1));
        b.enclosed_u.push_back(layer.get<Tensor>("u").gather().squeeze(-1));
    }
    return b;
}

// a node of affine-bab as CORA.cpp counts it: +inf empty, else its best value, -inf without one
double aux_affine_bound(const Reply &node) {
    double best = -std::numeric_limits<double>::infinity();
    for (const double v : node.get<std::vector<double>>("values")) {
        best = std::max(best, v);
    }
    return node.get<bool>("empty") ? std::numeric_limits<double>::infinity() : best;
}

// the searches of an interval in their order: the roots, then per polytope affine-bab, crown-bab
void aux_searches(const Reply &box, std::vector<nn::NnVerifyGuide> &searches) {
    const auto start = [&](int64_t polytope, bool affine) {
        nn::NnVerifyGuide g;
        g.box_case = box.get<int64_t>("case");
        g.polytope = polytope;
        g.affine = affine;
        searches.push_back(std::move(g));
        return &searches.back();
    };
    if (box.has("roots")) {
        const Reply roots = box.member("roots");
        nn::NnVerifyGuide *g = start(-1, false);
        g->polytopes = roots.get<std::vector<int64_t>>("polytopes");
        g->root = roots.get<Tensor>("bounds").gather().data();
    }
    // the polytopes that the roots left open
    for (const Reply &search : box.list("searches")) {
        const auto polytope = search.get<int64_t>("polytope");
        if (search.has("affine")) {
            const Reply affine = search.member("affine");
            nn::NnVerifyGuide *g = start(polytope, true);
            g->root = {affine.get<double>("root")};
            for (const Reply &node : affine.list("nodes")) {
                g->bounds.push_back({aux_affine_bound(node)});
            }
        }
        if (search.has("crown")) {
            const Reply crown = search.member("crown");
            nn::NnVerifyGuide *g = start(polytope, false);
            g->root = crown.get<Tensor>("root").gather().data();
            const cora::Tensor nodes = crown.get<Tensor>("nodes").gather();
            for (int64_t i = 0; i < nodes.shape()[0]; ++i) {
                g->bounds.push_back(nodes.slice(0, i, i + 1).data());
            }
        }
    }
}


// The verifiers -----------------------------------------------------------------------------------

// the run of the loop on the property, the options by CORA.cpp's names
NnVerifyRun verify_zonotack(const NeuralNetwork &nn, const NnProperty &property,
                            const NnVerifyOptions &o, const nn::NnVerifyChoices *choices) {
    // the network, the property (A flat by polytope) and the options the loop reads
    std::string dtype;
    std::vector<Operand> args = aux_problem(nn, property, dtype);
    args.insert(args.end(), {// the queue, the falsification, the splits and the refinement
                             {"mini_batch_size", o.mini_batch_size},
                             {"max_verif_iter", o.max_verif_iter},
                             {"verify_dequeue_type", o.verify_dequeue_type},
                             {"verify_enqueue_type", o.verify_enqueue_type},
                             {"bab_falsification_method", o.bab_falsification_method},
                             {"falsification_order", o.falsification_order},
                             {"root_check_first", o.root_check_first},
                             {"max_candidates", o.max_candidates},
                             {"num_splits", o.num_splits},
                             {"num_dimensions", o.num_dimensions},
                             {"input_split_heuristic", o.input_split_heuristic},
                             {"refinement_max_iter", o.refinement_max_iter},
                             {"refinement_min_move", o.refinement_min_move},
                             {"polytope_bound_approx_max_iter", o.polytope_bound_approx_max_iter},
                             {"verified_margin", o.verified_margin},
                             {"frad_smoothing", numerics::kFradSmoothing},
                             {"heuristic_gradient", numerics::kHeuristicGradient},
                             // CORA's ReLU rows: counted only (inf: every ReLU neuron)
                             {"relu_constraints_all", std::isinf(o.num_relu_constraints)},
                             {"num_relu_constraints", std::isinf(o.num_relu_constraints)
                                                          ? int64_t(0)
                                                          : int64_t(o.num_relu_constraints)}});
    aux_bounding_options(o, args);
    args.push_back({"fourier_motzkin_order", o.fourier_motzkin_order});
    args.push_back({"remember_point_splits_only", o.remember_point_splits_only});
    args.push_back({"trace", true});
    if (choices) {
        args.push_back({"split_choices", Wire(aux_choices(choices->splits), dtype)});
        args.push_back({"relu_row_choices", Wire(aux_choices(choices->relu_neurons), dtype)});
    }
    const Reply r = ask("neuralNetwork.verifyZonotack", args);
    // the verdict, the counterexample, the batches and the counts
    NnVerifyRun run;
    run.status = r.get<std::string>("status");
    if (run.status == "sat") {
        run.x = r.get<Tensor>("x").gather().squeeze(-1);
        run.y = r.get<Tensor>("y").gather().squeeze(-1);
    }
    for (const Reply &batch : r.list("batches")) {
        std::vector<NnVerifySet> sets;
        for (const Reply &set : batch.list("sets")) {
            sets.push_back({set.get<Tensor>("x").gather().squeeze(-1),
                            set.get<Tensor>("r").gather().squeeze(-1),
                            set.get<Tensor>("lower").gather().squeeze(-1),
                            set.get<int64_t>("case"),
                            {}});
            // its bounds after each step on the slopes
            for (const Tensor &lower : set.get<std::vector<Tensor>>("alpha_lower")) {
                sets.back().alpha_lower.push_back(lower.gather().squeeze(-1));
            }
        }
        run.batches.push_back(std::move(sets));
    }
    for (const char *key : {"iterations", "boxes", "check_verified", "empty_children",
                            "point_children", "refined_children", "queue_peak", "relu_rows"}) {
        run.counts[key] = double(r.get<int64_t>(key));
    }
    return run;
}

NnReluBabRun verify_relu_bab(const NeuralNetwork &nn, const NnProperty &property,
                             const NnVerifyOptions &o,
                             const std::vector<nn::NnReluBabGuide> &guides) {
    // the network, the property and the options of relu-bab and of CROWN's bounds at the root
    std::string dtype;
    std::vector<Operand> args = aux_problem(nn, property, dtype, true);
    const int64_t steps = std::max<int64_t>(1, o.relu_bab_crown_iterations);
    args.insert(args.end(), {{"verified_margin", o.verified_margin},
                             {"backward_bound", o.backward_bound},
                             {"relu_bab_faces", o.relu_bab_faces},
                             {"relu_bab_crown_rounds", o.relu_bab_crown_rounds},
                             {"relu_bab_crown_iterations", o.relu_bab_crown_iterations},
                             {"relu_bab_crown_step", o.relu_bab_crown_step},
                             {"beta1_pow", aux_powers(0.9, steps)},
                             {"beta2_pow", aux_powers(0.999, steps)},
                             {"adam_floor", numerics::kAdamEpsilon}});
    const double gens = std::max(o.num_init_gens, o.relu_bab_init_gens);
    if (std::isfinite(gens)) {
        args.push_back({"relu_bab_init_gens", int64_t(gens)});
    }
    args.push_back({"guides", Wire(aux_relu_guides(guides, property), dtype)});
    args.push_back({"trace", true});
    // the verdict, the counts and the bound of every node
    const Reply r = ask("neuralNetwork.verifyReluBab", args);
    NnReluBabRun run;
    run.status = r.get<std::string>("status");
    run.open_polytopes = double(r.get<int64_t>("open_polytopes"));
    run.nodes = double(r.get<int64_t>("nodes"));
    const cora::Tensor bounds = r.get<Tensor>("bounds").gather();
    if (run.nodes > 0) {
        run.bounds = bounds.data();
    }
    for (const Reply &box : r.list("boxes")) {
        run.layer_bounds.push_back(aux_layer_bounds(box));
        for (const Reply &search : box.list("searches")) {
            run.searches.push_back({box.get<int64_t>("case"), search.get<int64_t>("polytope"),
                                    search.get<int64_t>("nodes")});
        }
    }
    return run;
}

NnCrownBabRun verify_crown_bab(const NeuralNetwork &nn, const NnProperty &property,
                               const NnVerifyOptions &o,
                               const std::vector<nn::NnVerifyGuide> *guides, int64_t frontier) {
    // the network, the property and the options of crown-bab and of CROWN's bounds at the root
    std::string dtype;
    std::vector<Operand> args = aux_problem(nn, property, dtype, true);
    const int64_t most =
        std::max({o.relu_bab_crown_iterations, o.crown_bab_steps, o.crown_bab_root_steps});
    args.insert(args.end(), {{"verified_margin", o.verified_margin},
                             {"crown_bab_steps", o.crown_bab_steps},
                             {"crown_bab_root_steps", o.crown_bab_root_steps},
                             {"crown_bab_alpha_step", o.crown_bab_alpha_step},
                             {"crown_bab_beta_step", o.crown_bab_beta_step},
                             {"crown_bab_batch", o.crown_bab_batch},
                             {"crown_bab_witnesses", o.crown_bab_witnesses},
                             {"relu_bab_crown_rounds", o.relu_bab_crown_rounds},
                             {"relu_bab_crown_iterations", o.relu_bab_crown_iterations},
                             {"relu_bab_crown_step", o.relu_bab_crown_step},
                             {"max_candidates", o.max_candidates},
                             // the open nodes at most; the batches: no limit a test reaches
                             {"frontier", frontier},
                             {"batches", int64_t(1) << 30},
                             {"beta1_pow", aux_powers(0.9, most)},
                             {"beta2_pow", aux_powers(0.999, most)},
                             {"adam_floor", numerics::kAdamEpsilon}});
    // the root's generators: verify's and relu_bab_init_gens, the larger (CORA.cpp's)
    const double gens = std::max(o.num_init_gens, o.relu_bab_init_gens);
    if (std::isfinite(gens)) {
        args.push_back({"relu_bab_init_gens", int64_t(gens)});
    }
    if (o.affine_bab) {
        args.insert(args.end(),
                    {{"affine_bab", true},
                     {"affine_bab_slopes", o.affine_bab_slopes},
                     {"affine_bab_polyak", o.affine_bab_polyak},
                     {"affine_bab_batch", o.affine_bab_batch},
                     {"affine_target", o.verified_margin + numerics::kVerifiedMargin},
                     {"frontier_bytes",
                      o.relu_bab_frontier_bytes > 0 ? o.relu_bab_frontier_bytes : int64_t(1) << 40},
                     {"machine_eps", machine_eps()},
                     {"empty_side", numerics::kEmptySide},
                     {"tiny", numerics::kTiny}});
    }
    if (guides) {
        args.push_back({"guides", Wire(aux_guides(*guides), dtype)});
    }
    args.push_back({"trace", true});
    const Reply r = ask("neuralNetwork.verifyCrownBab", args);
    // the verdict, the counterexample and the counts
    NnCrownBabRun run;
    run.status = r.get<std::string>("status");
    if (run.status == "sat") {
        run.x = r.get<Tensor>("x").gather().squeeze(-1);
        run.y = r.get<Tensor>("y").gather().squeeze(-1);
    }
    for (const char *key : {"open_polytopes", "nodes", "verified_nodes"}) {
        run.counts[key] = double(r.get<int64_t>(key));
    }
    if (o.affine_bab) {
        run.counts["affine_verified"] = double(r.get<int64_t>("affine_verified"));
        run.counts["affine_nodes"] = double(r.get<int64_t>("affine_nodes"));
    }
    if (r.has("root_margin")) {
        run.root_margin = r.get<double>("root_margin");
    }
    // the bounds of its layers, roots and nodes
    for (const Reply &box : r.list("boxes")) {
        run.layer_bounds.push_back(aux_layer_bounds(box));
        aux_searches(box, run.searches);
    }
    return run;
}

// the attack's options as CORA.cpp's constructor resolves them (fgsm by its own), the draws
NnPgdRun verify_pgd(const NeuralNetwork &nn, const NnProperty &property, const NnVerifyOptions &o,
                    const std::string &method, int64_t rounds, int64_t attack_batch,
                    const std::vector<cora::Tensor> &draws) {
    const bool fgsm = method == "fgsm";
    // the powers 0.9^s and 0.999^s of the polish (the C library's pow, as the attack takes them)
    std::vector<double> beta1, beta2;
    for (int64_t s = 0; s < (fgsm ? 0 : o.pgd_polish_steps); ++s) {
        beta1.push_back(std::pow(0.9, double(s + 1)));
        beta2.push_back(std::pow(0.999, double(s + 1)));
    }
    // the draws, one matrix each
    Json wire = Json::array();
    for (const cora::Tensor &d : draws) {
        wire.push(Tensor(d).to_json());
    }
    const double step = fgsm ? 1.0 : o.pgd_step_size;
    // the network, the property and the attack
    std::string dtype;
    std::vector<Operand> args = aux_problem(nn, property, dtype);
    args.insert(args.end(),
                {{"method", method == "center" ? "center" : "pgd"},
                 // the steps, the restarts, the hops and the polish (fgsm: one step of the radius)
                 {"steps", fgsm ? int64_t(1) : o.pgd_steps},
                 {"restarts", fgsm ? int64_t(1) : o.pgd_restarts},
                 {"targeted", !fgsm && o.pgd_targeted},
                 {"sizes", aux_list(o.pgd_step_sizes.empty() || fgsm ? std::vector<double>{step}
                                                                     : o.pgd_step_sizes)},
                 {"decay", o.pgd_decay},
                 {"decay_at", aux_list(fgsm ? std::vector<double>{} : o.pgd_decay_at)},
                 {"step_decay", fgsm ? 1.0 : o.pgd_step_decay},
                 {"momentum", fgsm ? 0.0 : o.pgd_momentum},
                 {"hops", fgsm ? int64_t(0) : o.pgd_hops},
                 {"hop_steps", o.pgd_hop_steps},
                 {"hop_keep", o.pgd_hop_keep},
                 {"hop_jumps",
                  aux_list(o.pgd_hop_jumps.empty() ? std::vector<double>{0.4} : o.pgd_hop_jumps)},
                 // the polish and the deterministic mode
                 {"polish_steps", fgsm ? int64_t(0) : o.pgd_polish_steps},
                 {"polish_step", o.pgd_polish_step},
                 {"polish_keep", o.pgd_polish_keep},
                 {"polish_every", o.pgd_polish_every},
                 {"max_candidates", o.max_candidates},
                 {"attack_batch", attack_batch},
                 {"rounds", rounds},
                 {"adam_floor", kPgdAdamFloor},
                 {"polish_gate", kPgdPolishGate},
                 {"beta1_pow", aux_list(beta1)},
                 {"beta2_pow", aux_list(beta2)},
                 {"draws", Wire(wire, dtype)}});
    const Reply r = ask("neuralNetwork.verifyPgd", args);
    // the counterexample, the counts and the descents
    NnPgdRun run;
    run.found = r.get<bool>("found");
    if (run.found) {
        run.x = r.get<Tensor>("x").gather().squeeze(-1);
        run.y = r.get<Tensor>("y").gather().squeeze(-1);
    }
    run.iterations = r.get<int64_t>("iterations");
    run.evaluations = r.get<int64_t>("evaluations");
    run.candidates = r.get<int64_t>("candidates");
    run.drawn = r.get<int64_t>("drawn");
    for (const Reply &d : r.list("descents")) {
        run.descents.push_back({d.get<Tensor>("x").gather(), d.get<Tensor>("best_x").gather(),
                                d.get<Tensor>("best_loss").gather().squeeze(-1),
                                d.get<std::vector<bool>>("best_set")});
    }
    return run;
}

// the scores of one row, the inputs that are not given left out (zero)
std::pair<cora::Tensor, std::vector<bool>> verify_heuristic(const std::string &name,
                                                            const HeuristicInputs &in,
                                                            const std::vector<int64_t> &splits,
                                                            int64_t first_id, bool only_unstable) {
    std::vector<Operand> args{{"name", name},
                              {"l", aux_column(in.l)},
                              {"u", aux_column(in.u)},
                              {"offset", numerics::kHeuristicGradient},
                              {"splits", splits},
                              {"first_id", first_id},
                              {"only_unstable", only_unstable}};
    if (in.er.defined()) {
        args.push_back({"er", aux_column(in.er)});
    }
    if (in.sens.defined()) {
        args.push_back({"sens", aux_column(in.sens)});
    }
    if (in.grad.defined()) {
        args.push_back({"grad", aux_column(in.grad)});
    }
    const Reply r = ask("neuralNetwork.verifyHeuristic", args);
    return {r.get<Tensor>("score").gather().squeeze(-1), r.get<std::vector<bool>>("candidate")};
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
