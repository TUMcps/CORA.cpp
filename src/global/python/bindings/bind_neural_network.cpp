// bind_neural_network - the Python binding of neural network
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/methods.h"
#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/avg_pool2d.h"
#include "cora/nn/layer/linear/batch_norm.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/conv_transpose2d.h"
#include "cora/nn/layer/linear/elementwise_affine.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/linear/lip_constr_linear.h"
#include "cora/nn/layer/nonlinear/cos.h"
#include "cora/nn/layer/nonlinear/cube.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/floor.h"
#include "cora/nn/layer/nonlinear/group_sort.h"
#include "cora/nn/layer/nonlinear/inv_sqrt_root.h"
#include "cora/nn/layer/nonlinear/inverse.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/product.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/root.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/layer/nonlinear/sin.h"
#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/layer/nonlinear/square.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/explain_options.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/random_options.h"
#include "cora/nn/neural_network/options/reduce_options.h"
#include "cora/nn/neural_network/options/refine_options.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/neural_network/reduced_network.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bind_methods.h"
#include "global/python/bindings/bindings.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <dictobject.h>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::specification;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The error of the regression line from its name.
RegressionError regression_error_of(const std::string &name) {
    if (name != "extremum" && name != "bracket") {
        CORA_FAIL(Error::wrong_value,
                  "regression_error must be 'extremum' or 'bracket', got " + name);
    }
    return name == "extremum" ? RegressionError::extremum : RegressionError::bracket;
}

/// The method of the polynomial over an activation from its name.
PolyMethod poly_method_of(const std::string &name) {
    static const std::vector<std::pair<std::string, PolyMethod>> methods{
        {"singh", PolyMethod::singh},
        {"regression", PolyMethod::regression},
        {"ridgeregression", PolyMethod::ridge_regression},
        {"bernstein", PolyMethod::bernstein},
        {"taylor", PolyMethod::taylor},
        {"bounds", PolyMethod::bounds},
        {"throw-catch", PolyMethod::throw_catch}};
    for (const auto &[key, method] : methods) {
        if (key == name) {
            return method;
        }
    }
    CORA_FAIL(Error::wrong_value,
              "poly_method must be 'singh', 'regression', 'ridgeregression', 'bernstein', "
              "'taylor', 'bounds' or 'throw-catch', got " +
                  name);
}

/// The orders per layer of a list: an int, a list of ints (one per neuron), or None per layer.
std::vector<std::vector<int>> nn_orders_of(const py::object &orders) {
    std::vector<std::vector<int>> out;
    if (orders.is_none()) {
        return out;
    }
    for (const py::handle layer : orders) {
        if (layer.is_none()) {
            out.emplace_back();
        } else if (py::isinstance<py::int_>(layer)) {
            out.push_back({py::cast<int>(layer)});
        } else {
            out.push_back(py::cast<std::vector<int>>(layer));
        }
    }
    return out;
}

/// Refuses a keyword that is no option of the network's evaluation; the message lists the options.
void refuse_unknown_nn_options(const py::kwargs &kwargs) {
    const std::vector<std::string> known = {"add_approx_error_to_gi",
                                            "bound_approx",
                                            "do_pre_order_reduction",
                                            "max_gens_post",
                                            "num_generators",
                                            "orders",
                                            "poly_method",
                                            "regression_error",
                                            "remove_gi",
                                            "use_approx_error"};
    std::string list;
    for (const std::string &name : known) {
        list += (list.empty() ? "" : ", ") + name;
    }
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        if (std::find(known.begin(), known.end(), key) == known.end()) {
            const std::string hint = did_you_mean(key, known);
            CORA_FAIL(Error::redundant_name_value_pair,
                      "unknown keyword '" + key + "'" + hint +
                          (hint.empty() ? "; the options are " : " The options are ") + list);
        }
    }
}

/// The options of the network's evaluation from keyword arguments.
NnOptions nn_options_of(const py::kwargs &kwargs) {
    refuse_unknown_nn_options(kwargs);
    NnOptions options;
    // a keyword that is given and not None sets its field
    const auto read = [&](const char *key, auto &field) {
        if (kwargs.contains(key) && !kwargs[key].is_none()) {
            field = py::cast<std::decay_t<decltype(field)>>(kwargs[key]);
        }
    };
    read("add_approx_error_to_gi", options.add_approx_error_to_gi);
    read("num_generators", options.num_generators);
    read("max_gens_post", options.max_gens_post);
    read("do_pre_order_reduction", options.do_pre_order_reduction);
    read("use_approx_error", options.use_approx_error);
    read("bound_approx", options.bound_approx);
    if (kwargs.contains("remove_gi") && !kwargs["remove_gi"].is_none()) {
        options.remove_gi = py::cast<bool>(kwargs["remove_gi"]);
    }
    if (kwargs.contains("poly_method")) {
        options.poly_method = poly_method_of(py::cast<std::string>(kwargs["poly_method"]));
    }
    if (kwargs.contains("regression_error")) {
        options.regression_error =
            regression_error_of(py::cast<std::string>(kwargs["regression_error"]));
    }
    if (kwargs.contains("orders")) {
        options.orders = nn_orders_of(kwargs["orders"]);
    }
    return options;
}

/// The options of the plant's alg "lin" and of the network from keyword arguments. The plant takes
/// every field of alg::Linearization (time_step is required); `extra` names the keywords of the
/// caller, and any other keyword is refused.
ClosedLoopOptions closed_loop_options(const py::kwargs &kwargs,
                                      const std::vector<std::string> &extra) {
    ClosedLoopOptions options;
    required(kwargs, "time_step");
    py::dict rest; // a copy: the keys used are removed
    for (const auto &item : kwargs) {
        rest[item.first] = item.second;
    }
    options.plant = fill(alg::Linearization{}, rest);
    const std::vector<std::string> network = {"add_approx_error_to_gi", "poly_method",
                                              "regression_error"};
    if (rest.contains("add_approx_error_to_gi")) {
        options.nn.add_approx_error_to_gi = py::cast<bool>(rest["add_approx_error_to_gi"]);
    }
    if (rest.contains("poly_method")) {
        options.nn.poly_method = poly_method_of(py::cast<std::string>(rest["poly_method"]));
    }
    if (rest.contains("regression_error")) {
        options.nn.regression_error =
            regression_error_of(py::cast<std::string>(rest["regression_error"]));
    }
    // what is left must be a keyword of the caller
    std::vector<std::string> known = field_names<alg::Linearization>();
    for (const std::string &k : network) {
        known.push_back(k);
    }
    for (const std::string &k : extra) {
        known.push_back(k);
    }
    for (const std::string &k : known) {
        if (rest.contains(k.c_str())) {
            PyDict_DelItemString(rest.ptr(), k.c_str());
        }
    }
    refuse_leftovers(rest, known);
    return options;
}

/// The specification of keyword arguments: spec and the optional spec_time = (t0, t1).
std::optional<TimedSpecification> timed_specification(const py::kwargs &kwargs) {
    if (!kwargs.contains("spec") || kwargs["spec"].is_none()) {
        return std::nullopt;
    }
    TimedSpecification out{py::cast<Specification>(kwargs["spec"])};
    if (kwargs.contains("spec_time") && !kwargs["spec_time"].is_none()) {
        const auto t = py::cast<std::array<double, 2>>(kwargs["spec_time"]);
        out.time = std::make_pair(t[0], t[1]);
    }
    return out;
}

/// The specifications of keyword arguments: specs, a list of Specification or of (Specification,
/// (t0, t1)) pairs that must all hold, or the one of spec.
TimedSpecifications timed_specifications(const py::kwargs &kwargs) {
    TimedSpecifications out;
    if (kwargs.contains("specs") && !kwargs["specs"].is_none()) {
        for (const py::handle item : kwargs["specs"]) {
            // a pair (specification, (t0, t1)) or a specification for all times
            if (py::isinstance<py::tuple>(item)) {
                const py::tuple pair = item.cast<py::tuple>();
                TimedSpecification one{py::cast<Specification>(pair[0])};
                if (pair.size() > 1 && !pair[1].is_none()) {
                    const auto t = py::cast<std::array<double, 2>>(pair[1]);
                    one.time = std::make_pair(t[0], t[1]);
                }
                out.push_back(one);
            } else {
                out.push_back(TimedSpecification{py::cast<Specification>(item)});
            }
        }
    } else if (const auto one = timed_specification(kwargs)) {
        out.push_back(*one);
    }
    return out;
}

/// A linear layer of its class (Linear, Conv2d, ...; a plain Layer last), or none.
std::optional<AnyLayer> aux_linear_layer(const py::handle &item) {
    if (py::isinstance<Linear>(item)) {
        return item.cast<Linear>();
    }
    if (py::isinstance<Identity>(item)) {
        return item.cast<Identity>();
    }
    if (py::isinstance<Gather>(item)) {
        return item.cast<Gather>();
    }
    if (py::isinstance<Conv2d>(item)) {
        return item.cast<Conv2d>();
    }
    if (py::isinstance<ConvTranspose2d>(item)) {
        return item.cast<ConvTranspose2d>();
    }
    if (py::isinstance<ElementwiseAffine>(item)) {
        return item.cast<ElementwiseAffine>();
    }
    if (py::isinstance<BatchNorm>(item)) {
        return item.cast<BatchNorm>();
    }
    if (py::isinstance<AvgPool2d>(item)) {
        return item.cast<AvgPool2d>();
    }
    if (py::isinstance<LipConstrLinear>(item)) {
        return item.cast<LipConstrLinear>();
    }
    if (py::isinstance<Layer>(item)) {
        return item.cast<Layer>();
    }
    return std::nullopt;
}

/// The parameters of the prototypes below: the matrix 1, the vector 0 and a 1 x 1 kernel.
Tensor aux_eye() { return Tensor::eye(1); }
Tensor aux_zero() { return Tensor::zeros({1}); }
Tensor aux_kernel() { return Tensor::ones({1, 1, 1, 1}); }

/// The Python object of a layer of the class of the prototype: its base part is the layer's.
template <class L, class Base>
py::object aux_as(L prototype, const Base &layer) {
    static_cast<Base &>(prototype) = layer;
    return py::cast(std::move(prototype));
}

/// The Python object of an entry of a network's list, of the class its name gives (Linear,
/// Conv2d, ReLU, Softmax, ...; a plain Layer for "layer"). A prototype of each class takes the
/// entry's data, so that a gather or a convolution, which have no matrix, come back too.
py::object aux_layer_object(const AnyLayer &layer) {
    using Make = std::function<py::object(const AnyLayer &)>;
    static const std::map<std::string, Make> classes = {
        // the linear layers: their map
        {"layer", [](const AnyLayer &l) { return py::cast(l.map()); }},
        {"linear",
         [](const AnyLayer &l) { return aux_as(Linear(aux_eye(), aux_zero()), l.map()); }},
        {"identity", [](const AnyLayer &l) { return aux_as(Identity(1), l.map()); }},
        {"gather", [](const AnyLayer &l) { return aux_as(Gather({0}, 1, aux_zero()), l.map()); }},
        {"conv2d",
         [](const AnyLayer &l) {
             return aux_as(Conv2d(aux_kernel(), aux_zero(), {1, 1, 1}), l.map());
         }},
        {"conv_transpose2d",
         [](const AnyLayer &l) {
             return aux_as(ConvTranspose2d(aux_kernel(), aux_zero(), {1, 1, 1}), l.map());
         }},
        {"elementwise_affine",
         [](const AnyLayer &l) {
             return aux_as(ElementwiseAffine(aux_eye().reshape({1}), aux_zero(), 1), l.map());
         }},
        {"batch_norm",
         [](const AnyLayer &l) {
             const Tensor one = aux_eye().reshape({1});
             return aux_as(BatchNorm(one, aux_zero(), aux_zero(), one, {1}), l.map());
         }},
        {"avg_pool2d",
         [](const AnyLayer &l) { return aux_as(AvgPool2d({1, 1}, {1, 1, 1}), l.map()); }},
        {"lip_constr_linear",
         [](const AnyLayer &l) { return aux_as(LipConstrLinear(aux_eye(), aux_zero()), l.map()); }},
        // the activations and the layers of several steps: the whole entry
        {"relu", [](const AnyLayer &l) { return aux_as(ReLU(), l); }},
        {"sigmoid", [](const AnyLayer &l) { return aux_as(Sigmoid(), l); }},
        {"tanh", [](const AnyLayer &l) { return aux_as(Tanh(), l); }},
        {"square", [](const AnyLayer &l) { return aux_as(Square(), l); }},
        {"sign", [](const AnyLayer &l) { return aux_as(Sign(), l); }},
        {"exp", [](const AnyLayer &l) { return aux_as(Exp(), l); }},
        {"reciprocal", [](const AnyLayer &l) { return aux_as(Reciprocal(), l); }},
        {"product", [](const AnyLayer &l) { return aux_as(Product(), l); }},
        {"floor", [](const AnyLayer &l) { return aux_as(Floor(), l); }},
        {"cube", [](const AnyLayer &l) { return aux_as(Cube(), l); }},
        {"inverse", [](const AnyLayer &l) { return aux_as(Inverse(), l); }},
        {"sin", [](const AnyLayer &l) { return aux_as(Sin(), l); }},
        {"cos", [](const AnyLayer &l) { return aux_as(Cos(), l); }},
        {"root", [](const AnyLayer &l) { return aux_as(Root(), l); }},
        {"inv_sqrt_root", [](const AnyLayer &l) { return aux_as(InvSqrtRoot(), l); }},
        {"softplus", [](const AnyLayer &l) { return aux_as(Softplus(), l); }},
        {"group_sort", [](const AnyLayer &l) { return aux_as(GroupSort(), l); }},
        {"softmax", [](const AnyLayer &l) { return aux_as(Softmax(), l); }},
        {"max_pool2d", [](const AnyLayer &l) { return aux_as(MaxPool2d({1, 1}, {1, 1, 1}), l); }},
        {"composite",
         [](const AnyLayer &l) { return aux_as(Composite({{}}, Aggregation::add), l); }},
    };
    return classes.at(layer.name())(layer);
}

/// The options of a block from the keywords max_rows (None: every row) and width; the others
/// those of cora.set_display_options.
DisplayOptions aux_display_options(const py::kwargs &kwargs) {
    DisplayOptions options = display_options();
    for (const auto &[key, value] : kwargs) {
        const std::string name = py::cast<std::string>(key);
        if (name == "max_rows") {
            options.max_rows =
                value.is_none() ? std::nullopt : std::optional<int64_t>(py::cast<int64_t>(value));
        } else if (name == "width") {
            options.width = py::cast<int64_t>(value);
        } else {
            CORA_FAIL(Error::wrong_value,
                      "the options of a display are max_rows and width, got " + name);
        }
    }
    return options;
}

/// net.display(max_rows=..., width=...): the block with the options.
std::string aux_display(const NeuralNetwork &nn, const py::kwargs &kwargs) {
    return nn.display(aux_display_options(kwargs));
}

/// net.graph(width=...): the graph drawn in the terminal.
std::string aux_graph(const NeuralNetwork &nn, const py::kwargs &kwargs) {
    return nn.graph(aux_display_options(kwargs));
}

/// The layers of a network as given, each an object of its class.
py::list aux_layers(const NeuralNetwork &nn) {
    py::list out;
    for (const AnyLayer &layer : nn.layers()) {
        out.append(aux_layer_object(layer));
    }
    return out;
}

/// One entry of a network's list: a layer object (Linear, ReLU(), Softmax(), Composite(...), ...)
/// or the pair (W, b), the short form of Linear(W, b).
AnyLayer aux_any_layer(const py::handle &item) {
    if (py::isinstance<AnyLayer>(item)) {
        return item.cast<AnyLayer>();
    }
    // a linear layer keeps the name of its class
    if (const std::optional<AnyLayer> linear = aux_linear_layer(item)) {
        return *linear;
    }
    if (py::isinstance<py::tuple>(item) || py::isinstance<py::list>(item)) {
        const py::sequence pair = item.cast<py::sequence>();
        if (pair.size() == 2) {
            return {tensor_of(pair[0], "the weights"), point_of(pair[1], "the bias")};
        }
    }
    CORA_FAIL(Error::wrong_value,
              "a layer is a layer object (Linear, Conv2d, ReLU(), Softmax(), Composite(...), ...) "
              "or a pair (W, b), got " +
                  std::string(py::str(py::type::of(item).attr("__name__"))));
}

/// The entries of a network's list (or of a path of a composite).
std::vector<AnyLayer> aux_any_layers(const py::iterable &layers) {
    std::vector<AnyLayer> out;
    for (const py::handle item : layers) {
        out.push_back(aux_any_layer(item));
    }
    return out;
}

/// The options of a convolution from its keywords.
Conv2dOptions aux_conv_options(const std::array<int64_t, 2> &stride,
                               const std::array<int64_t, 2> &dilation,
                               const std::array<int64_t, 4> &pads, int64_t groups) {
    return {stride, dilation, pads, groups};
}

/// The weights of a layer as an array (None for a convolution or a gather: no matrix).
py::object aux_weights(const Layer &layer) {
    return layer.W.defined() ? values(layer.W) : py::none();
}

/// The bias of a layer as an array.
py::object aux_bias(const Layer &layer) { return values(layer.b); }

/// The residuals of a layer as pairs (source, map or None).
py::list aux_residuals(const Layer &layer) {
    py::list out;
    for (const Residual &r : layer.residuals) {
        out.append(py::make_tuple(r.source, r.map ? py::cast(*r.map) : py::none()));
    }
    return out;
}

/// Sets the residuals of a layer from pairs (source, map or None).
void aux_set_residuals(Layer &layer, const py::iterable &residuals) {
    layer.residuals.clear();
    for (const py::handle r : residuals) {
        const py::sequence pair = r.cast<py::sequence>();
        const py::object map = pair[1];
        layer.residuals.push_back(
            {pair[0].cast<int64_t>(),
             map.is_none() ? nullptr : std::make_shared<Layer>(map.cast<Layer>())});
    }
}

/// The aggregation of a composite by name.
Aggregation aux_aggregation(const std::string &name) {
    if (name != "add" && name != "concat") {
        CORA_FAIL(Error::wrong_value, "the aggregation must be 'add' or 'concat', got " + name);
    }
    return name == "add" ? Aggregation::add : Aggregation::concat;
}

/// A composite of the paths, each a list of layers, joined by the aggregation's name.
Composite aux_composite(const py::iterable &paths, const std::string &aggregation,
                        const std::vector<std::vector<int64_t>> &output_shapes,
                        int64_t concat_dim) {
    std::vector<std::vector<AnyLayer>> out;
    for (const py::handle path : paths) {
        out.push_back(aux_any_layers(path.cast<py::iterable>()));
    }
    return {out, aux_aggregation(aggregation), output_shapes, concat_dim};
}

/// The class of an activation with the size as its only argument.
template <class A>
void aux_bind_activation(py::module_ &m, const char *name, const char *doc, const char *init) {
    py::class_<A, AnyLayer>(m, name, doc).def(py::init<int64_t>(), py::arg("size") = -1, init);
}

/// The classes of the layers of a network's list (cora/nn/layer).
void aux_bind_layers(py::module_ &m) {
    py::class_<Layer>(m, "Layer", docs::Layer)
        .def_property_readonly("W", &aux_weights, docs::Layer_W)
        .def_property_readonly("b", &aux_bias, docs::Layer_b)
        .def_readwrite("source", &Layer::source, docs::Layer_source)
        .def_property("residuals", &aux_residuals, &aux_set_residuals, docs::Layer_residuals)
        .def("inputs", &Layer::inputs, docs::Layer_inputs)
        .def("outputs", &Layer::outputs, docs::Layer_outputs);
    py::class_<AnyLayer>(m, "AnyLayer", docs::AnyLayer)
        .def_property_readonly("name", &AnyLayer::name, docs::AnyLayer_name)
        .def_property_readonly("size", &AnyLayer::size, docs::AnyLayer_size);
    py::class_<Linear, Layer>(m, "Linear", docs::Linear)
        .def(py::init([](const py::object &W, const py::object &b) {
                 return Linear(tensor_of(W, "the weights"), point_of(b, "the bias"));
             }),
             py::arg("W"), py::arg("b"), docs::Linear_Linear);
    py::class_<Identity, Layer>(m, "Identity", docs::Identity)
        .def(py::init<int64_t>(), py::arg("n"), docs::Identity_Identity);
    py::class_<Gather, Layer>(m, "Gather", docs::Gather)
        .def(py::init([](const std::vector<int64_t> &index, int64_t inputs, const py::object &bias,
                         const py::object &scale) {
                 return Gather(index, inputs, point_of(bias, "the bias"),
                               scale.is_none() ? Tensor() : point_of(scale, "the scale"));
             }),
             py::arg("index"), py::arg("inputs"), py::arg("bias"), py::arg("scale") = py::none(),
             docs::Gather_Gather);
    py::class_<Conv2d, Layer>(m, "Conv2d", docs::Conv2d)
        .def(py::init([](const py::object &kernel, const py::object &bias,
                         const std::vector<int64_t> &input, const std::array<int64_t, 2> &stride,
                         const std::array<int64_t, 2> &dilation, const std::array<int64_t, 4> &pads,
                         int64_t groups) {
                 return Conv2d(tensor_of(kernel, "the kernel"), point_of(bias, "the bias"), input,
                               aux_conv_options(stride, dilation, pads, groups));
             }),
             py::arg("kernel"), py::arg("bias"), py::arg("input"),
             py::arg("stride") = std::array<int64_t, 2>{1, 1},
             py::arg("dilation") = std::array<int64_t, 2>{1, 1},
             py::arg("pads") = std::array<int64_t, 4>{0, 0, 0, 0}, py::arg("groups") = 1,
             docs::Conv2d_Conv2d);
    py::class_<ConvTranspose2d, Layer>(m, "ConvTranspose2d", docs::ConvTranspose2d)
        .def(py::init([](const py::object &kernel, const py::object &bias,
                         const std::vector<int64_t> &output, const std::array<int64_t, 2> &stride,
                         const std::array<int64_t, 2> &dilation, const std::array<int64_t, 4> &pads,
                         int64_t groups) {
                 return ConvTranspose2d(tensor_of(kernel, "the kernel"), point_of(bias, "the bias"),
                                        output, aux_conv_options(stride, dilation, pads, groups));
             }),
             py::arg("kernel"), py::arg("bias"), py::arg("output"),
             py::arg("stride") = std::array<int64_t, 2>{1, 1},
             py::arg("dilation") = std::array<int64_t, 2>{1, 1},
             py::arg("pads") = std::array<int64_t, 4>{0, 0, 0, 0}, py::arg("groups") = 1,
             docs::ConvTranspose2d_ConvTranspose2d);
    py::class_<ElementwiseAffine, Layer>(m, "ElementwiseAffine", docs::ElementwiseAffine)
        .def(py::init([](const py::object &scale, const py::object &offset, int64_t n) {
                 return ElementwiseAffine(point_of(scale, "the scale"),
                                          point_of(offset, "the offset"), n);
             }),
             py::arg("scale"), py::arg("offset"), py::arg("n"),
             docs::ElementwiseAffine_ElementwiseAffine);
    py::class_<BatchNorm, Layer>(m, "BatchNorm", docs::BatchNorm)
        .def(py::init([](const py::object &scale, const py::object &offset, const py::object &mean,
                         const py::object &var, const std::vector<int64_t> &input, double epsilon) {
                 return BatchNorm(point_of(scale, "the scale"), point_of(offset, "the offset"),
                                  point_of(mean, "the mean"), point_of(var, "the variance"), input,
                                  epsilon);
             }),
             py::arg("scale"), py::arg("offset"), py::arg("mean"), py::arg("var"), py::arg("input"),
             py::arg("epsilon") = numerics::kBatchNormEpsilon, docs::BatchNorm_BatchNorm);
    py::class_<AvgPool2d, Layer>(m, "AvgPool2d", docs::AvgPool2d)
        .def(py::init<const std::array<int64_t, 2> &, const std::vector<int64_t> &,
                      const std::array<int64_t, 2> &, const std::array<int64_t, 4> &>(),
             py::arg("pool"), py::arg("input"), py::arg("stride") = std::array<int64_t, 2>{0, 0},
             py::arg("pads") = std::array<int64_t, 4>{0, 0, 0, 0}, docs::AvgPool2d_AvgPool2d);
    py::class_<LipConstrLinear, Layer>(m, "LipConstrLinear", docs::LipConstrLinear)
        .def(py::init([](const py::object &W, const py::object &b, double lambda) {
                 return LipConstrLinear(tensor_of(W, "the weights"), point_of(b, "the bias"),
                                        lambda);
             }),
             py::arg("W"), py::arg("b"), py::arg("lambda_") = 1.0,
             docs::LipConstrLinear_LipConstrLinear);
    aux_bind_activation<ReLU>(m, "ReLU", docs::ReLU, docs::ReLU_ReLU);
    aux_bind_activation<Sigmoid>(m, "Sigmoid", docs::Sigmoid, docs::Sigmoid_Sigmoid);
    aux_bind_activation<Tanh>(m, "Tanh", docs::Tanh, docs::Tanh_Tanh);
    aux_bind_activation<Square>(m, "Square", docs::Square, docs::Square_Square);
    aux_bind_activation<Sign>(m, "Sign", docs::Sign, docs::Sign_Sign);
    aux_bind_activation<Exp>(m, "Exp", docs::Exp, docs::Exp_Exp);
    aux_bind_activation<Reciprocal>(m, "Reciprocal", docs::Reciprocal, docs::Reciprocal_Reciprocal);
    aux_bind_activation<Product>(m, "Product", docs::Product, docs::Product_Product);
    aux_bind_activation<Floor>(m, "Floor", docs::Floor, docs::Floor_Floor);
    aux_bind_activation<Cube>(m, "Cube", docs::Cube, docs::Cube_Cube);
    aux_bind_activation<Inverse>(m, "Inverse", docs::Inverse, docs::Inverse_Inverse);
    aux_bind_activation<Sin>(m, "Sin", docs::Sin, docs::Sin_Sin);
    aux_bind_activation<Cos>(m, "Cos", docs::Cos, docs::Cos_Cos);
    aux_bind_activation<Root>(m, "Root", docs::Root, docs::Root_Root);
    aux_bind_activation<InvSqrtRoot>(m, "InvSqrtRoot", docs::InvSqrtRoot,
                                     docs::InvSqrtRoot_InvSqrtRoot);
    aux_bind_activation<Softmax>(m, "Softmax", docs::Softmax, docs::Softmax_Softmax);
    py::class_<Softplus, AnyLayer>(m, "Softplus", docs::Softplus)
        .def(py::init<double, int64_t>(), py::arg("sharpness") = 1.0, py::arg("size") = -1,
             docs::Softplus_Softplus);
    py::class_<GroupSort, AnyLayer>(m, "GroupSort", docs::GroupSort)
        .def(py::init<int64_t, int64_t>(), py::arg("group_size") = 2, py::arg("size") = -1,
             docs::GroupSort_GroupSort);
    py::class_<MaxPool2d, AnyLayer>(m, "MaxPool2d", docs::MaxPool2d)
        .def(py::init<const std::array<int64_t, 2> &, const std::vector<int64_t> &,
                      const std::array<int64_t, 2> &>(),
             py::arg("pool"), py::arg("input"), py::arg("stride") = std::array<int64_t, 2>{0, 0},
             docs::MaxPool2d_MaxPool2d);
    py::class_<Composite, AnyLayer>(m, "Composite", docs::Composite)
        .def(py::init(&aux_composite), py::arg("paths"), py::arg("aggregation"),
             py::arg("output_shapes") = std::vector<std::vector<int64_t>>{},
             py::arg("concat_dim") = 0, docs::Composite_Composite);
}

/// Images (N, channels, height, width), or one, as rows for a network that starts with a
/// convolution of this shape; other points as they are.
Tensor aux_flat_inputs(const NeuralNetwork &nn, const Tensor &x) {
    const std::vector<int64_t> shape = nn.input_shape(), given = x.shape();
    const std::size_t rank = shape.size();
    if (rank < 2 || given.size() < rank ||
        !std::equal(shape.rbegin(), shape.rend(), given.rbegin())) {
        return x;
    }
    std::vector<int64_t> rows(given.begin(), given.end() - std::ptrdiff_t(rank));
    rows.push_back(nn.input_dim());
    return x.reshape(rows);
}

using RuleTable =
    std::remove_reference_t<decltype(dynamics::methods::neur_net_contr_sys_verify_split())>;

/// The rule of a split from a name, or from a function that `given` keeps.
std::string aux_split_rule(const py::object &rule, std::optional<RuleTable::Given> &given) {
    if (py::isinstance<py::str>(rule)) {
        return py::cast<std::string>(rule);
    }
    const RuleTable &table = dynamics::methods::neur_net_contr_sys_verify_split();
    const py::function f = py::cast<py::function>(rule);
    const std::string name = python_name(f);
    given.emplace(table, name, python_method(table, name, f, python_count(f)));
    return kGiven;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_neural_network(py::module_ &m) {
    // the layers of a network's list
    aux_bind_layers(m);
    // the network: layers, activations, and the evaluation on points and sets
    py::class_<NeuralNetwork>(m, "NeuralNetwork", docs::NeuralNetwork)
        .def(py::init(
                 [](const py::iterable &layers) { return NeuralNetwork(aux_any_layers(layers)); }),
             py::arg("layers"), docs::NeuralNetwork_NeuralNetwork_vectorAnyLayer)
        // the layers as given, each an object of its class; their table with options, the graph
        .def_property_readonly("layers", &aux_layers, docs::NeuralNetwork_layers)
        .def("display", &aux_display, docs::NeuralNetwork_display)
        .def("graph", &aux_graph, docs::NeuralNetwork_graph)
        .def_property_readonly("input_dim", &NeuralNetwork::input_dim,
                               docs::NeuralNetwork_input_dim)
        .def_property_readonly("input_shape", &NeuralNetwork::input_shape,
                               docs::NeuralNetwork_input_shape)
        // the counts of neurons and parameters
        .def("num_neurons", &NeuralNetwork::num_neurons, docs::NeuralNetwork_num_neurons)
        .def("num_params", &NeuralNetwork::num_params, docs::NeuralNetwork_num_params)
        .def_property_readonly("output_dim", &NeuralNetwork::output_dim,
                               docs::NeuralNetwork_output_dim)
        // the outputs at points, the enclosure of the outputs over a set, and the pairs
        .def(
            "evaluate",
            [](const NeuralNetwork &nn, const py::object &x,
               const py::kwargs &kwargs) -> py::object {
                refuse_unknown_nn_options(kwargs); // points take no option, but no wrong one either
                if (py::isinstance<Zonotope>(x)) {
                    return py::cast(nn.evaluate(py::cast<Zonotope>(x), nn_options_of(kwargs)));
                }
                if (py::isinstance<PolyZonotope>(x)) {
                    return py::cast(nn.evaluate(py::cast<PolyZonotope>(x), nn_options_of(kwargs)));
                }
                if (py::isinstance<ConZonotope>(x)) {
                    return py::cast(
                        nn.evaluate_con_zonotope(py::cast<ConZonotope>(x), nn_options_of(kwargs)));
                }
                // the points one per row (N, in), or one point (in)
                const Tensor points = aux_flat_inputs(nn, point_of(x, "the points"));
                if (points.ndim() == 1) {
                    return values(nn.evaluate(points.expand_dims(0)).squeeze(0));
                }
                return matrix(nn.evaluate(points));
            },
            py::arg("x"), docs::NeuralNetwork_evaluate_Tensor)
        // the network on Taylor models
        .def(
            "evaluate_taylm",
            [](const NeuralNetwork &nn, const std::vector<Taylm> &x, const py::kwargs &kwargs) {
                return nn.evaluate_taylm(x, nn_options_of(kwargs));
            },
            py::arg("x"), docs::NeuralNetwork_evaluate_taylm)
        // the Jacobian at a point
        .def(
            "sensitivity",
            [](const NeuralNetwork &nn, const py::object &x) {
                const Tensor point = tensor_of(x, "the point");
                return matrix(nn.sensitivity(point.reshape({point.numel()})));
            },
            py::arg("x"), docs::NeuralNetwork_sensitivity)
        // the generator reduction of a batch
        .def_static(
            "reduce_generators",
            [](const py::object &c, const py::object &G, int64_t max_gens) {
                const ZonotopeBatch R = NeuralNetwork::reduce_generators(
                    {point_of(c, "the centers"), tensor_of(G, "G"), Tensor()}, max_gens);
                return py::make_tuple(matrix(R.c), matrix(R.G));
            },
            py::arg("c"), py::arg("G"), py::arg("max_gens"), docs::NeuralNetwork_reduce_generators)
        // the polynomials of an activation region by region
        .def_static(
            "find_region_polys",
            [](const AnyLayer &layer, double tol, int order, double l_max, double u_max,
               const std::vector<double> &p_start, double d_start, const std::vector<double> &p_end,
               double d_end) {
                // the regions as dicts, from -inf to inf
                py::list out;
                for (const RegionPoly &r : NeuralNetwork::find_region_polys(
                         layer, tol, order, l_max, u_max, p_start, d_start, p_end, d_end)) {
                    py::dict d;
                    d["l"] = r.l;
                    d["u"] = r.u;
                    d["p"] = r.p;
                    d["d"] = r.d;
                    out.append(d);
                }
                return out;
            },
            py::arg("layer"), py::arg("tol"), py::arg("order"), py::arg("l_max"), py::arg("u_max"),
            py::arg("p_start"), py::arg("d_start"), py::arg("p_end"), py::arg("d_end"),
            docs::NeuralNetwork_find_region_polys)
        .def(
            "compute_reduced_network",
            // the options by name
            [](const NeuralNetwork &nn, const Zonotope &X, bool dynamic_buckets,
               const std::optional<std::vector<double>> &bucket_tol, bool input_compression,
               const std::vector<double> &reduction_rate, int min_searches, uint64_t seed) {
                ReduceOptions o;
                o.dynamic_buckets = dynamic_buckets;
                if (bucket_tol) {
                    o.bucket_tol = *bucket_tol;
                }
                o.input_compression = input_compression;
                o.reduction_rate = reduction_rate;
                o.min_searches = min_searches;
                o.seed = seed;
                // the reduction, and its parts as a dict
                const ReducedNetwork R = nn.compute_reduced_network(X, o);
                // the error interval and the mask of the merged neurons per layer, or None
                const auto list = [](const std::vector<Tensor> &ts) {
                    py::list out;
                    for (const Tensor &t : ts) {
                        out.append(t.defined() ? py::object(values(t)) : py::none());
                    }
                    return out;
                };
                // the network, the error intervals, the merged neurons, the rates and the set
                py::dict d;
                d["network"] = py::cast(R.net);
                d["offset_center"] = list(R.offset_center);
                d["offset_radius"] = list(R.offset_radius);
                d["merged"] = list(R.merged);
                d["reduction_rate"] = R.reduction_rate;
                d["output"] = py::cast(R.output);
                return d;
            },
            py::arg("X"), py::arg("dynamic_buckets") = false, py::arg("bucket_tol") = py::none(),
            py::arg("input_compression") = false, py::arg("reduction_rate") = std::vector<double>{},
            py::arg("min_searches") = 10, py::arg("seed") = 1,
            docs::NeuralNetwork_compute_reduced_network)
        // a batch of zonotopes through the network
        .def(
            "evaluate_zonotope_batch",
            [](const NeuralNetwork &nn, const py::object &c, const py::object &G,
               double num_approx_err, const std::string &poly_method,
               const std::string &approx_error_order, bool hold_lines) {
                // the options by name
                ZonotopeBatchOptions o;
                o.num_approx_err = num_approx_err;
                o.poly_method = poly_method;
                o.approx_error_order = approx_error_order;
                o.hold_lines = hold_lines;
                // the batch through the network, as numpy arrays
                const ZonotopeBatch Y =
                    nn.evaluate_zonotope_batch(point_of(c, "the centers"), tensor_of(G, "G"), o);
                return py::make_tuple(matrix(Y.c), matrix(Y.G),
                                      Y.dr.defined() ? py::object(matrix(Y.dr)) : py::none());
            },
            py::arg("c"), py::arg("G"),
            py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
            py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
            py::arg("hold_lines") = false,
            "CORA's evaluateZonotopeBatch: the centers (B, n) and generators (B, q, n) of a "
            "batch "
            "of zonotopes through the network, as (c, G, dr); dr is None unless an error has "
            "no "
            "generator (num_approx_err). hold_lines: the activations' lines (slope, offset, "
            "error) "
            "are constants for autograd (CORA's exact_backprop false); the values are the same")
        // the gradient at points, and its bounds over an interval
        .def(
            "backprop",
            [](const NeuralNetwork &nn, const py::object &x, const py::object &grad_out) {
                return matrix(
                    nn.backprop(point_of(x, "the points"), point_of(grad_out, "grad_out")));
            },
            py::arg("x"), py::arg("grad_out"), docs::backprop)
        .def(
            "backprop_interval_batch",
            [](const NeuralNetwork &nn, const py::object &l, const py::object &u,
               const py::object &gl, const py::object &gu) {
                const auto [lo, hi] = nn.backprop_interval_batch(
                    point_of(l, "l"), point_of(u, "u"), point_of(gl, "gl"), point_of(gu, "gu"));
                return py::make_tuple(matrix(lo), matrix(hi));
            },
            py::arg("l"), py::arg("u"), py::arg("gl"), py::arg("gu"),
            "CORA's backpropIntervalBatch: the bounds (gl, gu) of the input gradient over the "
            "interval "
            "[l, u] from the bounds at the output")
        // the bounds of the activation layers, the order of the inputs and the normal form
        .def(
            "propagate_bounds",
            [](const NeuralNetwork &nn, const py::list &bounds, int64_t i) {
                // one (l, u) or None per layer
                std::vector<NnBounds> in;
                for (const py::handle h : bounds) {
                    in.push_back(h.is_none() ? NnBounds{}
                                             : NnBounds{point_of(h.cast<py::tuple>()[0], "l"),
                                                        point_of(h.cast<py::tuple>()[1], "u")});
                }
                // the bounds after, one pair or None per layer
                py::list out;
                for (const NnBounds &b : nn.propagate_bounds(in, i)) {
                    out.append(b.l.defined() ? py::object(py::make_tuple(values(b.l), values(b.u)))
                                             : py::none());
                }
                return out;
            },
            py::arg("bounds"), py::arg("i"), docs::propagate_bounds)
        .def(
            "input_neuron_order",
            [](const NeuralNetwork &nn, const std::string &method, const py::object &x,
               const std::vector<int64_t> &input_size) {
                return nn.input_neuron_order(method, point_of(x, "x"), input_size);
            },
            py::arg("method"), py::arg("x"), py::arg("input_size") = std::vector<int64_t>{},
            docs::input_neuron_order)
        .def("normal_form", &NeuralNetwork::normal_form, docs::normal_form)
        // the explanation of a classification, and the attack it uses
        .def(
            "explain",
            [](const NeuralNetwork &nn, const py::object &x, int64_t label, double epsilon,
               const std::string &method, const std::string &feat_order_method,
               const std::vector<int64_t> &feat_order, const std::string &refine_method,
               const std::vector<int64_t> &input_size, const std::vector<double> &refine_steps,
               const std::string &bucket_type, double output_threshold, double timeout,
               uint64_t seed) {
                // the options by name
                ExplainOptions o;
                o.method = method;
                o.feat_order_method = feat_order_method;
                o.feat_order = feat_order;
                // the refinement, the threshold and the seed
                o.refine_method = refine_method;
                o.input_size = input_size;
                o.refine_steps = refine_steps;
                o.bucket_type = bucket_type;
                o.output_threshold = output_threshold;
                o.timeout = timeout;
                o.seed = seed;
                // the explanation as (freed, order, times)
                const Tensor point = point_of(x, "x");
                const Explanation e = nn.explain(point.reshape({point.numel()}), label, epsilon, o);
                return py::make_tuple(e.freed, e.feat_order, e.times);
            },
            // the arguments with CORA's defaults
            py::arg("x"), py::arg("label"), py::arg("epsilon"), py::arg("method") = "standard",
            py::arg("feat_order_method") = "sensitivity",
            py::arg("feat_order") = std::vector<int64_t>{}, py::arg("refine_method") = "all",
            py::arg("input_size") = std::vector<int64_t>{},
            py::arg("refine_steps") = std::vector<double>{}, py::arg("bucket_type") = "static",
            py::arg("output_threshold") = 0.0,
            py::arg("timeout") = std::numeric_limits<double>::infinity(), py::arg("seed") = 1,
            docs::explain)
        .def(
            "compute_fgsm_attack",
            [](const NeuralNetwork &nn, const py::object &x, const py::object &t, double epsilon,
               const std::optional<py::object> &mask) {
                // the mask as a vector
                Tensor mask_vec;
                if (mask) {
                    mask_vec = point_of(*mask, "mask");
                }
                return matrix(nn.compute_fgsm_attack(
                    point_of(x, "x"), point_of(t, "t"), epsilon,
                    mask_vec.defined() ? mask_vec.reshape({mask_vec.numel()}) : Tensor()));
            },
            py::arg("x"), py::arg("t"), py::arg("epsilon"), py::arg("mask") = py::none(),
            docs::compute_fgsm_attack)
        // the pairs (x, N(x)) of a set, the input rows kept
        .def(
            "evaluate_with_input",
            [](const NeuralNetwork &nn, const py::object &X,
               const py::kwargs &kwargs) -> py::object {
                if (py::isinstance<PolyZonotope>(X)) {
                    return py::cast(
                        nn.evaluate_with_input(py::cast<PolyZonotope>(X), nn_options_of(kwargs)));
                }
                return py::cast(
                    nn.evaluate_with_input(py::cast<Zonotope>(X), nn_options_of(kwargs)));
            },
            py::arg("X"),
            "The set of the pairs (x, N(x)) of a zonotope or polynomial zonotope X (keywords "
            "as "
            "evaluate)")
        // the approximation errors of the activations, and one step of refine on the orders
        .def(
            "approx_errors",
            [](const NeuralNetwork &nn, const PolyZonotope &X, const py::kwargs &kwargs) {
                return nn.approx_errors(X, nn_options_of(kwargs));
            },
            py::arg("X"),
            "Per layer, the radius of the approximation error of each neuron when X goes "
            "through "
            "the network (CORA's refine_heu); empty for a layer without a nonlinear activation")
        // the copy, and the orders of the refinable layers
        .def(
            "__copy__", [](const NeuralNetwork &nn) { return nn; },
            "CORA's copyNeuralNetwork: an independent copy (a network is a value)")
        .def(
            "order_pattern",
            [](const NeuralNetwork &nn, const std::vector<std::vector<int>> &orders) {
                return nn.order_pattern(orders);
            },
            py::arg("orders") = std::vector<std::vector<int>>{}, docs::order_pattern)
        // a random dense network, the weights drawn again, and the weights cast
        .def_static(
            "random",
            [](int64_t inputs, int64_t outputs, int64_t layers, int64_t hidden,
               const AnyLayer &activation, uint64_t seed) {
                RandomOptions o;
                o.inputs = inputs;
                o.outputs = outputs;
                o.layers = layers;
                o.hidden = hidden;
                o.activation = activation;
                o.seed = seed;
                return NeuralNetwork::random(o);
            },
            py::arg("inputs") = 0, py::arg("outputs") = 0, py::arg("layers") = 0,
            py::arg("hidden") = 0, py::arg("activation") = Sigmoid(), py::arg("seed") = 1,
            "CORA's generateRandom: a dense network of random layers (0: drawn as CORA draws "
            "it)")
        .def("init_weights", &NeuralNetwork::init_weights, py::arg("method") = "glorot",
             py::arg("seed") = 1, py::arg("layers") = std::vector<int64_t>{}, docs::init_weights)
        // the weights in another dtype, and the gradients of a loss at batched zonotopes
        .def(
            "to",
            [](const NeuralNetwork &nn, const std::string &dtype, const std::string &device) {
                if (dtype != "float32" && dtype != "float64") {
                    CORA_FAIL(Error::wrong_value, "dtype is 'float32' or 'float64'");
                }
                return nn.to(dtype == "float32" ? DType::float32 : DType::float64, device);
            },
            py::arg("dtype"), py::arg("device") = "",
            "CORA's castWeights: the network with every weight in the dtype, on the device")
        // the gradients at the input sets of a loss at the output sets of a batch
        .def(
            "backprop_zonotope_batch",
            [](const NeuralNetwork &nn, const py::object &c, const py::object &G,
               const py::object &grad_c, const py::object &grad_gen,
               const std::optional<py::object> &grad_dr, double num_approx_err,
               const std::string &poly_method, const std::string &approx_error_order, bool exact) {
                // the options by name
                ZonotopeBatchOptions o;
                o.num_approx_err = num_approx_err;
                o.poly_method = poly_method;
                o.approx_error_order = approx_error_order;
                // the gradients at the input as (c, G)
                const ZonotopeBatch g = nn.backprop_zonotope_batch(
                    point_of(c, "the centers"), tensor_of(G, "G"), point_of(grad_c, "grad_c"),
                    tensor_of(grad_gen, "grad_gen"),
                    grad_dr ? point_of(*grad_dr, "grad_dr") : Tensor(), o, exact);
                return py::make_tuple(matrix(g.c), matrix(g.G));
            },
            // the arguments, then the documentation
            py::arg("c"), py::arg("G"), py::arg("grad_c"), py::arg("grad_gen"),
            py::arg("grad_dr") = py::none(),
            py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
            py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
            py::arg("exact") = false, docs::backprop_zonotope_batch)
        .def("refinable_layers", &NeuralNetwork::refinable_layers, docs::refinable_layers)
        .def(
            "refine",
            [](const NeuralNetwork &nn, const py::object &orders,
               const std::vector<std::vector<double>> &heuristic, int max_order,
               const std::string &type, const std::string &heuristic_name, double gamma,
               const py::object &x, uint64_t seed) {
                // the type and the heuristic by name
                RefineOptions options{.max_order = max_order, .gamma = gamma, .seed = seed};
                if (!x.is_none()) {
                    options.x = point_of(x, "x");
                }
                if (type != "all" && type != "layer" && type != "neuron") {
                    CORA_FAIL(Error::wrong_value, "type must be 'all', 'layer' or 'neuron'");
                }
                options.type = type == "all"     ? RefineType::all
                               : type == "layer" ? RefineType::layer
                                                 : RefineType::neuron;
                const std::pair<const char *, RefineHeuristic> names[] = {
                    {"approx_error", RefineHeuristic::approx_error},
                    {"layer_bias", RefineHeuristic::layer_bias},
                    {"all", RefineHeuristic::all},
                    {"sensitivity", RefineHeuristic::sensitivity},
                    {"both", RefineHeuristic::both},
                    {"random", RefineHeuristic::random}};
                // the heuristic by name
                const auto *const named =
                    std::find_if(std::begin(names), std::end(names),
                                 [&](const auto &entry) { return heuristic_name == entry.first; });
                if (named == std::end(names)) {
                    CORA_FAIL(Error::wrong_value, "heuristic must be 'approx_error', 'layer_bias', "
                                                  "'all', 'sensitivity', 'both' or 'random'");
                }
                options.heuristic = named->second;
                return nn.refine(nn_orders_of(orders), heuristic, options);
            },
            py::arg("orders"), py::arg("heuristic"), py::arg("max_order") = 5,
            py::arg("type") = "layer", py::arg("heuristic_name") = "approx_error",
            py::arg("gamma") = 0.1, py::arg("x") = py::none(), py::arg("seed") = 0, docs::refine);

    // the neural network controlled system: reach, simulate and verify with keyword options
    py::class_<NeurNetContrSys, Dynamics>(m, "NeurNetContrSys", docs::NeurNetContrSys)
        .def(py::init<NonlinearSys, NeuralNetwork, double>(), py::arg("plant"), py::arg("nn"),
             py::arg("dt"))
        .def_property_readonly("dt", &NeurNetContrSys::dt, docs::NeurNetContrSys_dt)
        // reach from a zonotope or a polynomial zonotope, with the options as keywords
        .def(
            "reach",
            [](const NeurNetContrSys &sys, const py::object &X0, double t_final,
               const py::kwargs &kwargs) -> py::object {
                const std::optional<Zonotope> U =
                    kwargs.contains("input_set") && !kwargs["input_set"].is_none()
                        ? std::optional<Zonotope>(py::cast<Zonotope>(kwargs["input_set"]))
                        : std::nullopt;
                const ClosedLoopOptions options =
                    closed_loop_options(kwargs, {"input_set", "spec", "spec_time"});
                const std::optional<TimedSpecification> spec = timed_specification(kwargs);
                if (py::isinstance<PolyZonotope>(X0)) {
                    return py::cast(
                        sys.reach(py::cast<PolyZonotope>(X0), U, t_final, options, spec));
                }
                return py::cast(sys.reach(py::cast<Zonotope>(X0), U, t_final, options, spec));
            },
            py::arg("initial_set"), py::arg("t_final"),
            // the keywords and the result
            docs::
                NeurNetContrSys_reach_Zonotope_optionalZonotope_double_ClosedLoopOptions_optionalTimedSpecification)
        // runs with the output held over a control period
        .def(
            "simulate",
            [](const NeurNetContrSys &sys, const py::object &x0, double t_final, double time_step,
               const py::object &u) {
                return sys.simulate(point_of(x0, "x0"),
                                    u.is_none() ? std::nullopt
                                                : std::optional<Tensor>(point_of(u, "u")),
                                    t_final, time_step);
            },
            py::arg("x0"), py::arg("t_final"), py::arg("time_step"), py::arg("u") = py::none(),
            docs::NeurNetContrSys_simulate)
        // CORA's verify: random runs, then the reach, and the verdict as a string
        .def(
            "verify",
            [](const NeurNetContrSys &sys, const py::object &X0, double t_final,
               int64_t num_samples, std::optional<std::reference_wrapper<cora::Rng>> rng_arg,
               const py::kwargs &kwargs) {
                // without a generator the runs are those of a fresh Rng(kSeed)
                cora::Rng fresh(cora::kSeed);
                cora::Rng &rng = rng_arg ? rng_arg->get() : fresh;
                const std::optional<Zonotope> U =
                    kwargs.contains("input_set") && !kwargs["input_set"].is_none()
                        ? std::optional<Zonotope>(py::cast<Zonotope>(kwargs["input_set"]))
                        : std::nullopt;
                const ClosedLoopOptions options =
                    closed_loop_options(kwargs, {"input_set", "spec", "spec_time", "specs",
                                                 "split_depth", "split_threads", "split_rule"});
                const TimedSpecifications specs = timed_specifications(kwargs);
                // the specification is required, the verdict of either kind of start set
                if (specs.empty()) {
                    CORA_FAIL(Error::wrong_value, "give the specification as spec= or specs=");
                }
                // the splitting of the initial set, then the verdict of either kind of start set
                VerifySplit split;
                if (kwargs.contains("split_depth")) {
                    split.depth = py::cast<int>(kwargs["split_depth"]);
                }
                if (kwargs.contains("split_threads")) {
                    split.max_threads = py::cast<int>(kwargs["split_threads"]);
                }
                std::optional<RuleTable::Given> given;
                if (kwargs.contains("split_rule")) {
                    split.rule = aux_split_rule(kwargs["split_rule"], given);
                }
                // the sets of the closed loop are reached from the start set
                const ClosedLoopVerdict v =
                    py::isinstance<PolyZonotope>(X0)
                        ? sys.verify(py::cast<PolyZonotope>(X0), U, t_final, options, specs,
                                     num_samples, rng, split)
                        : sys.verify(py::cast<Zonotope>(X0), U, t_final, options, specs,
                                     num_samples, rng, split);
                return v.verdict == Verdict::verified    ? "VERIFIED"
                       : v.verdict == Verdict::falsified ? "FALSIFIED"
                                                         : "UNKNOWN";
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("num_samples"),
            py::arg("rng") = py::none(),
            docs::
                NeurNetContrSys_verify_PolyZonotope_optionalZonotope_double_ClosedLoopOptions_TimedSpecifications_int64t_Rng_VerifySplit);

    // the block, the JSON object of the network
    auto network = py::reinterpret_borrow<py::class_<NeuralNetwork>>(m.attr("NeuralNetwork"));
    def_display(network);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
