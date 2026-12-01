// bind_neural_network - the Python binding of neural network
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The activation of a name: identity, relu, sigmoid, tanh, square, sign, exp, reciprocal,
/// product, floor, cube, inverse, sin, cos, softplus, root, inv_sqrt_root or group_sort.
Activation activation_of(const std::string &name) {
    if (name == "identity") return Activation::identity;
    if (name == "relu") return Activation::relu;
    if (name == "sigmoid") return Activation::sigmoid;
    if (name == "tanh") return Activation::tanh;
    if (name == "square") return Activation::square;
    if (name == "sign") return Activation::sign;
    if (name == "exp") return Activation::exp;
    if (name == "reciprocal") return Activation::reciprocal;
    if (name == "product") return Activation::product;
    if (name == "floor") return Activation::floor;
    if (name == "cube") return Activation::cube;
    if (name == "inverse") return Activation::inverse;
    if (name == "sin") return Activation::sin;
    if (name == "cos") return Activation::cos;
    // the layers of this port beyond VNN-COMP's
    if (name == "softplus") return Activation::softplus;
    if (name == "root") return Activation::root;
    if (name == "inv_sqrt_root") return Activation::inv_sqrt_root;
    if (name == "group_sort") return Activation::group_sort;
    CORA_FAIL(Error::wrong_value,
              "NeuralNetwork: the activation must be identity, relu, sigmoid, "
              "tanh, square, sign, exp, reciprocal, product, floor, cube, "
              "inverse, sin, cos, softplus, root, inv_sqrt_root or group_sort, got " +
                  name);
}

/// The error of the regression line from its name.
RegressionError regression_error_of(const std::string &name) {
    if (name != "extremum" && name != "bracket")
        CORA_FAIL(Error::wrong_value,
                  "regression_error must be 'extremum' or 'bracket', got " + name);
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
    for (const auto &[key, method] : methods)
        if (key == name) return method;
    CORA_FAIL(Error::wrong_value,
              "poly_method must be 'singh', 'regression', 'ridgeregression', 'bernstein', "
              "'taylor', 'bounds' or 'throw-catch', got " +
                  name);
}

/// The orders per layer of a list: an int, a list of ints (one per neuron), or None per layer.
std::vector<std::vector<int>> nn_orders_of(const py::object &orders) {
    std::vector<std::vector<int>> out;
    if (orders.is_none()) return out;
    for (const py::handle layer : orders) {
        if (layer.is_none())
            out.emplace_back();
        else if (py::isinstance<py::int_>(layer))
            out.push_back({py::cast<int>(layer)});
        else
            out.push_back(py::cast<std::vector<int>>(layer));
    }
    return out;
}

/// The options of the network's evaluation from keyword arguments.
NnOptions nn_options_of(const py::kwargs &kwargs) {
    NnOptions options;
    // a keyword that is given and not None sets its field
    const auto read = [&](const char *key, auto &field) {
        if (kwargs.contains(key) && !kwargs[key].is_none())
            field = py::cast<std::decay_t<decltype(field)>>(kwargs[key]);
    };
    read("add_approx_error_to_gi", options.add_approx_error_to_gi);
    read("num_generators", options.num_generators);
    read("max_gens_post", options.max_gens_post);
    read("do_pre_order_reduction", options.do_pre_order_reduction);
    read("use_approx_error", options.use_approx_error);
    read("bound_approx", options.bound_approx);
    if (kwargs.contains("remove_gi") && !kwargs["remove_gi"].is_none())
        options.remove_gi = py::cast<bool>(kwargs["remove_gi"]);
    if (kwargs.contains("poly_method"))
        options.poly_method = poly_method_of(py::cast<std::string>(kwargs["poly_method"]));
    if (kwargs.contains("regression_error"))
        options.regression_error =
            regression_error_of(py::cast<std::string>(kwargs["regression_error"]));
    if (kwargs.contains("orders")) options.orders = nn_orders_of(kwargs["orders"]);
    return options;
}

/// The options of the plant's alg "lin" and of the network from keyword arguments.
ClosedLoopOptions closed_loop_options(const py::kwargs &kwargs) {
    ClosedLoopOptions options;
    options.plant.time_step = py::cast<double>(required(kwargs, "time_step", "reach"));
    const auto read = [&](const char *key, auto &field) {
        if (kwargs.contains(key)) field = py::cast<std::decay_t<decltype(field)>>(kwargs[key]);
    };
    read("taylor_terms", options.plant.taylor_terms);
    read("zonotope_order", options.plant.zonotope_order);
    read("tensor_order", options.plant.tensor_order);
    read("error_order", options.plant.error_order);
    read("intermediate_order", options.plant.intermediate_order);
    read("add_approx_error_to_gi", options.nn.add_approx_error_to_gi);
    if (kwargs.contains("poly_method"))
        options.nn.poly_method = poly_method_of(py::cast<std::string>(kwargs["poly_method"]));
    if (kwargs.contains("regression_error"))
        options.nn.regression_error =
            regression_error_of(py::cast<std::string>(kwargs["regression_error"]));
    return options;
}

/// The specification of keyword arguments: spec and the optional spec_time = (t0, t1).
std::optional<TimedSpecification> timed_specification(const py::kwargs &kwargs) {
    if (!kwargs.contains("spec") || kwargs["spec"].is_none()) return std::nullopt;
    TimedSpecification out{py::cast<Specification>(kwargs["spec"])};
    if (kwargs.contains("spec_time") && !kwargs["spec_time"].is_none()) {
        const auto t = py::cast<std::array<double, 2>>(kwargs["spec_time"]);
        out.time = std::make_pair(t[0], t[1]);
    }
    return out;
}

/// The specifications of keyword arguments: specs, a list of Specification or of (Specification,
/// (t0, t1)) pairs that must all hold (CORA's add(spec1, spec2)), or the one of spec.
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

/// The sets of a closed-loop reach as a dict.
template <class S>
py::dict closed_loop_dict(const ClosedLoopReach<S> &R) {
    // the sets and times as lists, the state of the run as flags
    py::dict out;
    out["time_interval"] = py::cast(R.time_interval);
    out["time_point"] = py::cast(R.time_point);
    out["time"] = py::cast(R.time);
    out["completed"] = R.completed;
    out["violated"] = R.violated;
    out["exploded"] = R.exploded;
    return out;
}

NeuralNetwork::Layer aux_nn_map(const py::object &layer);

/// The linear map of a layer: a pair (W, b), or a dict of a conv2d, a gather or a matrix ('W').
NeuralNetwork::Layer aux_nn_map(const py::object &layer) {
    if (!py::isinstance<py::dict>(layer)) {
        const auto [W, b] = layer.cast<std::pair<py::object, py::object>>();
        return {tensor_of(W, "the weights"), point_of(b, "the bias")};
    }
    const py::dict d = layer.cast<py::dict>();
    // CORA's linear layers by name
    const auto vec = [&](const char *key) { return point_of(d[key], key); };
    if (d.contains("identity"))
        return NeuralNetwork::Layer::identity(d["identity"].cast<int64_t>());
    // scale .* x + offset
    if (d.contains("elementwise_affine"))
        return NeuralNetwork::Layer::elementwise_affine(
            point_of(d["elementwise_affine"], "the scale"), vec("offset"),
            d["inputs"].cast<int64_t>());
    if (d.contains("batch_norm"))
        return NeuralNetwork::Layer::batch_norm(
            point_of(d["batch_norm"], "the scale"), vec("offset"), vec("mean"), vec("var"),
            d["input"].cast<std::vector<int64_t>>(),
            d.contains("epsilon") ? d["epsilon"].cast<double>() : numerics::kBatchNormEpsilon);
    // the mean over each pool window
    if (d.contains("avg_pool2d"))
        return NeuralNetwork::Layer::avg_pool2d(
            d["avg_pool2d"].cast<std::array<int64_t, 2>>(), d["input"].cast<std::vector<int64_t>>(),
            d.contains("stride") ? d["stride"].cast<std::array<int64_t, 2>>()
                                 : std::array<int64_t, 2>{0, 0},
            d.contains("pads") ? d["pads"].cast<std::array<int64_t, 4>>()
                               : std::array<int64_t, 4>{0, 0, 0, 0});
    // the rows of W scaled down to the absolute sum lambda
    if (d.contains("lip_constr_linear"))
        return NeuralNetwork::Layer::lip_constr_linear(
            tensor_of(d["lip_constr_linear"], "the weights"), vec("bias"),
            d.contains("lambda") ? d["lambda"].cast<double>() : 1.0);
    const Tensor bias = point_of(d["bias"], "the bias");
    if (d.contains("W")) return {tensor_of(d["W"], "the weights"), bias};
    if (d.contains("gather"))
        return NeuralNetwork::Layer::gather(
            d["gather"].cast<std::vector<int64_t>>(), d["inputs"].cast<int64_t>(), bias,
            d.contains("scale") && !d["scale"].is_none() ? point_of(d["scale"], "the scale")
                                                         : Tensor());
    // a convolution with ONNX's attributes
    NeuralNetwork::Conv2d spec;
    if (d.contains("stride")) spec.stride = d["stride"].cast<std::array<int64_t, 2>>();
    if (d.contains("dilation")) spec.dilation = d["dilation"].cast<std::array<int64_t, 2>>();
    if (d.contains("pads")) spec.pads = d["pads"].cast<std::array<int64_t, 4>>();
    if (d.contains("groups")) spec.groups = d["groups"].cast<int64_t>();
    if (d.contains("conv_transpose2d"))
        return NeuralNetwork::Layer::conv_transpose2d(
            tensor_of(d["conv_transpose2d"], "the kernel"), bias,
            d["output"].cast<std::vector<int64_t>>(), spec);
    return NeuralNetwork::Layer::conv2d(tensor_of(d["conv2d"], "the kernel"), bias,
                                        d["input"].cast<std::vector<int64_t>>(), spec);
}

/// A layer of the NeuralNetwork constructor: a pair (W, b), or a dict of a conv2d, a gather or a
/// dense map ('W'), with its graph keys: 'source' and 'residuals' [{'source', 'map' (or None)}].
NeuralNetwork::Layer aux_nn_layer(const py::object &layer) {
    NeuralNetwork::Layer out = aux_nn_map(layer);
    if (!py::isinstance<py::dict>(layer)) return out;
    const py::dict d = layer.cast<py::dict>();
    if (d.contains("source") && !d["source"].is_none()) out.source = d["source"].cast<int64_t>();
    if (d.contains("residuals"))
        for (const py::handle r : d["residuals"]) {
            const py::dict rd = r.cast<py::dict>();
            NeuralNetwork::Residual res{rd["source"].cast<int64_t>(), nullptr};
            if (rd.contains("map") && !rd["map"].is_none())
                res.map = std::make_shared<NeuralNetwork::Layer>(aux_nn_map(rd["map"]));
            out.residuals.push_back(res);
        }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_neural_network(py::module_ &m) {
    // the network as a discrete-time system, then the network itself
    py::class_<NetworkSystemDT>(m, "NetworkSystemDT",
                                "A network as a discrete-time system (CORA's nonlinearSysDT).")
        .def_property_readonly("num_states", &NetworkSystemDT::num_states, "The state dimension")
        .def_property_readonly("num_inputs", &NetworkSystemDT::num_inputs,
                               "The number of offsets u: one per neuron of every layer")
        .def_property_readonly("num_outputs", &NetworkSystemDT::num_outputs, "The outputs")
        // the state, the output and the Jacobians
        .def(
            "next_state",
            [](const NetworkSystemDT &sys, const py::object &x, const py::object &u) {
                return values(sys.next_state(point_of(x, "x"), point_of(u, "u")));
            },
            py::arg("x"), py::arg("u"), "The next state: x")
        .def(
            "output",
            [](const NetworkSystemDT &sys, const py::object &x, const py::object &u) {
                return values(sys.output(point_of(x, "x"), point_of(u, "u")));
            },
            py::arg("x"), py::arg("u"), "The output y = f(x, u)")
        // C and D
        .def(
            "output_jacobian_x",
            [](const NetworkSystemDT &sys, const py::object &x) {
                return matrix(sys.output_jacobian_x(point_of(x, "x")));
            },
            py::arg("x"), "C = dy / dx")
        .def(
            "output_jacobian_u",
            [](const NetworkSystemDT &sys, const py::object &x, const py::object &u) {
                return matrix(sys.output_jacobian_u(point_of(x, "x"), point_of(u, "u")));
            },
            py::arg("x"), py::arg("u"), "D = dy / du");
    // the network: layers, activations, and the evaluation on points and sets
    py::class_<NeuralNetwork>(m, "NeuralNetwork",
                              "Affine layers with an activation after each (a ReLU after each "
                              "but the last by default).")
        .def(py::init([](const std::vector<py::object> &layers,
                         const std::optional<std::vector<std::string>> &activations) {
                 std::vector<NeuralNetwork::Layer> out;
                 out.reserve(layers.size());
                 for (const py::object &layer : layers) out.push_back(aux_nn_layer(layer));
                 if (!activations) return NeuralNetwork(out);
                 // one activation per layer
                 std::vector<Activation> acts;
                 for (const std::string &name : *activations) acts.push_back(activation_of(name));
                 return NeuralNetwork(out, acts);
             }),
             py::arg("layers"), py::arg("activations") = py::none(),
             "the layers as (W (out, in), b (out,)) pairs, first to last, or dicts {'conv2d': "
             "kernel, 'bias', 'input': (C, H, W), 'stride', 'dilation', 'pads', 'groups'} and "
             "{'gather': index, 'inputs', 'bias', optional 'scale'} or {'W', 'bias'} or CORA's "
             "linear layers {'identity': n}, {'elementwise_affine': scale, 'offset', 'inputs'}, "
             "{'batch_norm': scale, 'offset', 'mean', 'var', 'input', 'epsilon'}, {'avg_pool2d': "
             "(ph, pw), 'input', 'stride', 'pads'}, {'lip_constr_linear': W, 'bias', 'lambda'}, "
             "each with "
             "the optional graph keys "
             "'source' (the layer it reads, -1 the input) and 'residuals' ([{'source', 'map': a "
             "layer or None for the identity}], added), and optionally the activation of each: "
             "'identity', 'relu', 'sigmoid', 'tanh', 'square', 'sign', 'exp', 'reciprocal' or "
             "'product' (the halves' products, then zeros; for verify)")
        .def_property_readonly("input_dim", &NeuralNetwork::input_dim, "The number of inputs")
        // the counts of neurons and parameters
        .def("num_neurons", &NeuralNetwork::num_neurons,
             "The number of neurons in front of each layer and after the last (CORA's "
             "getNumNeurons)")
        .def("num_params", &NeuralNetwork::num_params,
             "The entries of all weights and biases of a dense network (CORA's getNumParams)")
        .def_property_readonly("output_dim", &NeuralNetwork::output_dim, "The number of outputs")
        // the outputs at points, the enclosure of the outputs over a set, and the pairs
        .def(
            "evaluate",
            [](const NeuralNetwork &nn, const py::object &x,
               const py::kwargs &kwargs) -> py::object {
                if (py::isinstance<Zonotope>(x))
                    return py::cast(nn.evaluate(py::cast<Zonotope>(x), nn_options_of(kwargs)));
                if (py::isinstance<PolyZonotope>(x))
                    return py::cast(nn.evaluate(py::cast<PolyZonotope>(x), nn_options_of(kwargs)));
                if (py::isinstance<ConZonotope>(x))
                    return py::cast(
                        nn.evaluate_con_zonotope(py::cast<ConZonotope>(x), nn_options_of(kwargs)));
                // the points one per row (N, in), or one point (in)
                const Tensor points = point_of(x, "the points");
                if (points.ndim() == 1)
                    return values(nn.evaluate(points.expand_dims(0)).squeeze(0));
                return matrix(nn.evaluate(points));
            },
            py::arg("x"),
            "The outputs at a point (in,) or at the rows of (N, in); for a zonotope or polynomial "
            "zonotope, a set that contains the outputs of every point. Keywords: poly_method "
            "('singh', 'regression', and for a polynomial zonotope 'ridgeregression', "
            "'bernstein', 'taylor', 'bounds', 'throw-catch'), regression_error ('extremum' or "
            "'bracket'), add_approx_error_to_gi, and for a polynomial zonotope orders (per layer: "
            "None, an int, or a list with one int per neuron), num_generators, max_gens_post, "
            "do_pre_order_reduction, remove_gi, use_approx_error; for a constrained zonotope "
            "(identity and ReLU layers) bound_approx")
        // the network on Taylor models
        .def(
            "evaluate_taylm",
            [](const NeuralNetwork &nn, const std::vector<Taylm> &x, const py::kwargs &kwargs) {
                return nn.evaluate_taylm(x, nn_options_of(kwargs));
            },
            py::arg("x"),
            "CORA's evaluateTaylm: the outputs of the network on one Taylor model per input. "
            "Keywords: poly_method ('singh', 'regression'), orders (per layer)")
        // the Jacobian at a point
        .def(
            "sensitivity",
            [](const NeuralNetwork &nn, const py::object &x) {
                const Tensor point = tensor_of(x, "the point");
                return matrix(nn.sensitivity(point.reshape({point.numel()})));
            },
            py::arg("x"), "The Jacobian (out, in) of the network at the point x (in,)")
        .def("nonlinear_sys_dt", &NeuralNetwork::nonlinear_sys_dt,
             "CORA's nonlinearSysDT: the network as a discrete-time system (state x, output "
             "y = f(x, u) with one offset per layer neuron)")
        // CORA's exp, softmax and max-pool layers, as the networks of their blocks
        .def_static(
            "exp_layer", [](int64_t n) { return NeuralNetwork(NeuralNetwork::exp_layer(n)); },
            py::arg("n"), "The network of CORA's nnExpLayer on n values")
        .def_static(
            "softmax_layer",
            [](int64_t n) { return NeuralNetwork(NeuralNetwork::softmax_layer(n)); }, py::arg("n"),
            "The network of CORA's nnSoftmaxLayer on n values: 1 / sum_j exp(x_j - x_i), two "
            "layers")
        .def_static(
            "max_pool2d_layer",
            [](const std::array<int64_t, 2> &pool, const std::vector<int64_t> &input,
               const std::array<int64_t, 2> &stride) {
                return NeuralNetwork(NeuralNetwork::max_pool2d_layer(pool, input, stride));
            },
            py::arg("pool"), py::arg("input"), py::arg("stride") = std::array<int64_t, 2>{0, 0},
            "The network of CORA's nnMaxPool2DLayer on the input (C, H, W): max(a, b) = b + "
            "relu(a - b) over each window, round by round")
        // CORA's softplus, root, inverse square root, group sort and composite layers
        .def_static(
            "softplus_layer",
            [](int64_t n, double sharpness) {
                return NeuralNetwork(NeuralNetwork::softplus_layer(n, sharpness));
            },
            py::arg("n"), py::arg("sharpness") = 1.0,
            "The network of CORA's nnSoftPlusLayer: log(1 + e^(k x)) / k on n values")
        // root and inverse square root
        .def_static(
            "root_layer", [](int64_t n) { return NeuralNetwork(NeuralNetwork::root_layer(n)); },
            py::arg("n"), "The network of CORA's nnRootLayer: sqrt(x) on n values (x >= 0)")
        .def_static(
            "inv_sqrt_root_layer",
            [](int64_t n) { return NeuralNetwork(NeuralNetwork::inv_sqrt_root_layer(n)); },
            py::arg("n"), "The network of CORA's nnInvSqrtRootLayer: x^(-1/2) on n values (x > 0)")
        // group sort
        .def_static(
            "group_sort_layer",
            [](int64_t n, int64_t group_size) {
                return NeuralNetwork(NeuralNetwork::group_sort_layer(n, group_size));
            },
            py::arg("n"), py::arg("group_size") = 2,
            "The network of CORA's nnGroupSortLayer: groups of consecutive neurons sorted "
            "ascending (points and backprop only)")
        .def_static(
            "composite_layer",
            // the branches, the aggregation, and the shapes of the outputs
            [](const std::vector<py::object> &branches, const std::string &aggregation,
               int64_t input_size, const std::vector<std::vector<int64_t>> &output_shapes,
               int64_t concat_dim) {
                // a branch is a network (its layers read the input first) or None (the input)
                std::vector<NeuralNetwork::Block> blocks;
                for (const py::object &b : branches) {
                    // None is the input itself
                    if (b.is_none()) {
                        blocks.emplace_back();
                        continue;
                    }
                    // its layers read the input, and the aggregation reads their last
                    const NeuralNetwork &nn = py::cast<const NeuralNetwork &>(b);
                    blocks.push_back({nn.layers(), nn.activations()});
                }
                // the aggregation by name
                if (aggregation != "add" && aggregation != "concat")
                    CORA_FAIL(Error::wrong_value,
                              "aggregation must be 'add' or 'concat', got " + aggregation);
                // the layers of all branches and the aggregation
                return NeuralNetwork(NeuralNetwork::composite_layer(
                    blocks, aggregation == "add" ? Aggregation::add : Aggregation::concat,
                    input_size, output_shapes, concat_dim));
            },
            // the arguments of the factory
            py::arg("branches"), py::arg("aggregation"), py::arg("input_size"),
            py::arg("output_shapes") = std::vector<std::vector<int64_t>>{},
            py::arg("concat_dim") = 0,
            // the docstring
            "The network of CORA's nnCompositeLayer: the branches (networks, or None for the "
            "input itself) on the same input, their outputs added or concatenated")
        // the generator reduction of a batch
        .def_static(
            "reduce_generators",
            [](const py::object &c, const py::object &G, int64_t max_gens) {
                const ZonotopeBatch R = NeuralNetwork::reduce_generators(
                    {point_of(c, "the centers"), tensor_of(G, "G"), Tensor()}, max_gens);
                return py::make_tuple(matrix(R.c), matrix(R.G));
            },
            py::arg("c"), py::arg("G"), py::arg("max_gens"),
            "CORA's generator reduction layer on a batch: (c, G) with max_gens generators; the "
            "shortest stay, the others become a box")
        // the buckets of an activation
        .def_static(
            "merge_buckets",
            [](const std::string &activation) {
                return NeuralNetwork::merge_buckets(activation_of(activation));
            },
            py::arg("activation"), "CORA's getMergeBuckets: the finite limits of the activation")
        .def_static(
            "find_region_polys",
            [](const std::string &activation, double tol, int order, double l_max, double u_max,
               const std::vector<double> &p_start, double d_start, const std::vector<double> &p_end,
               double d_end) {
                // the regions as dicts, from -inf to inf
                py::list out;
                for (const RegionPoly &r :
                     NeuralNetwork::find_region_polys(activation_of(activation), tol, order, l_max,
                                                      u_max, p_start, d_start, p_end, d_end)) {
                    py::dict d;
                    d["l"] = r.l;
                    d["u"] = r.u;
                    d["p"] = r.p;
                    d["d"] = r.d;
                    out.append(d);
                }
                return out;
            },
            py::arg("activation"), py::arg("tol"), py::arg("order"), py::arg("l_max"),
            py::arg("u_max"), py::arg("p_start"), py::arg("d_start"), py::arg("p_end"),
            py::arg("d_end"),
            "CORA's findRegionPolys: regions (dicts l, u, p, d) of the real line with a polynomial "
            "(highest power first) of error d below tol each")
        .def(
            "compute_reduced_network",
            // the options by name
            [](const NeuralNetwork &nn, const Zonotope &X, bool dynamic_buckets,
               const std::optional<std::vector<double>> &bucket_tol, bool input_compression,
               const std::vector<double> &reduction_rate, int min_searches, uint64_t seed) {
                ReduceOptions o;
                o.dynamic_buckets = dynamic_buckets;
                if (bucket_tol) o.bucket_tol = *bucket_tol;
                o.input_compression = input_compression;
                o.reduction_rate = reduction_rate;
                o.min_searches = min_searches;
                o.seed = seed;
                // the reduction, and its parts as a dict
                const ReducedNetwork R = nn.compute_reduced_network(X, o);
                // the error interval and the mask of the merged neurons per layer, or None
                const auto list = [](const std::vector<Tensor> &ts) {
                    py::list out;
                    for (const Tensor &t : ts)
                        out.append(t.defined() ? py::object(values(t)) : py::none());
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
            "CORA's computeReducedNetwork of the normal form on a zonotope X: a dict with the "
            "reduced 'network', the error intervals 'offset_center' and 'offset_radius' and the "
            "'merged' neurons per layer (None where none), 'reduction_rate' and the 'output' set")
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
                const ZonotopeBatch Y =
                    nn.evaluate_zonotope_batch(point_of(c, "the centers"), tensor_of(G, "G"), o);
                return py::make_tuple(matrix(Y.c), matrix(Y.G),
                                      Y.dr.defined() ? py::object(matrix(Y.dr)) : py::none());
            },
            py::arg("c"), py::arg("G"),
            py::arg("num_approx_err") = std::numeric_limits<double>::infinity(),
            py::arg("poly_method") = "bounds", py::arg("approx_error_order") = "sequential",
            py::arg("hold_lines") = false,
            "CORA's evaluateZonotopeBatch: the centers (B, n) and generators (B, q, n) of a batch "
            "of zonotopes through the network, as (c, G, dr); dr is None unless an error has no "
            "generator (num_approx_err). hold_lines: the activations' lines (slope, offset, error) "
            "are constants for autograd (CORA's exact_backprop false); the values are the same")
        // the gradient at points, and its bounds over a box
        .def(
            "backprop",
            [](const NeuralNetwork &nn, const py::object &x, const py::object &grad_out) {
                return matrix(
                    nn.backprop(point_of(x, "the points"), point_of(grad_out, "grad_out")));
            },
            py::arg("x"), py::arg("grad_out"),
            "CORA's backprop: the gradient (B, in) at the input for the gradient grad_out (B, out) "
            "at the output, at the points x (B, in)")
        .def(
            "backprop_interval_batch",
            [](const NeuralNetwork &nn, const py::object &l, const py::object &u,
               const py::object &gl, const py::object &gu) {
                const auto [lo, hi] = nn.backprop_interval_batch(
                    point_of(l, "l"), point_of(u, "u"), point_of(gl, "gl"), point_of(gu, "gu"));
                return py::make_tuple(matrix(lo), matrix(hi));
            },
            py::arg("l"), py::arg("u"), py::arg("gl"), py::arg("gu"),
            "CORA's backpropIntervalBatch: the bounds (gl, gu) of the input gradient over the box "
            "[l, u] from the bounds at the output")
        // the bounds of the activation layers, the order of the inputs and the normal form
        .def(
            "propagate_bounds",
            [](const NeuralNetwork &nn, const py::list &bounds, int64_t i) {
                // one (l, u) or None per layer
                std::vector<NnBounds> in;
                for (const py::handle h : bounds)
                    in.push_back(h.is_none() ? NnBounds{}
                                             : NnBounds{point_of(h.cast<py::tuple>()[0], "l"),
                                                        point_of(h.cast<py::tuple>()[1], "u")});
                // the bounds after, one pair or None per layer
                py::list out;
                for (const NnBounds &b : nn.propagate_bounds(in, i))
                    out.append(b.l.defined() ? py::object(py::make_tuple(values(b.l), values(b.u)))
                                             : py::none());
                return out;
            },
            py::arg("bounds"), py::arg("i"),
            "CORA's propagateBounds: the bounds per layer ((l, u) or None) after those of layer i "
            "went to the next activation layer")
        .def(
            "input_neuron_order",
            [](const NeuralNetwork &nn, const std::string &method, const py::object &x,
               const std::vector<int64_t> &input_size) {
                return nn.input_neuron_order(method, point_of(x, "x"), input_size);
            },
            py::arg("method"), py::arg("x"), py::arg("input_size") = std::vector<int64_t>{},
            "CORA's getInputNeuronOrder ('in-order', 'snake', 'sensitivity'; 0-based; "
            "input_size (C, H, W))")
        .def("normal_form", &NeuralNetwork::normal_form,
             "CORA's getNormalForm: the same function with the linear layers merged")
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
            "CORA's explain: (freed features, order tried, seconds per feature) of the point x of "
            "class label (0-based) within epsilon; method 'standard' or 'abstract+refine'")
        .def(
            "compute_fgsm_attack",
            [](const NeuralNetwork &nn, const py::object &x, const py::object &t, double epsilon,
               const std::optional<py::object> &mask) {
                // the mask as a vector
                Tensor mask_vec;
                if (mask) mask_vec = point_of(*mask, "mask");
                return matrix(nn.compute_fgsm_attack(
                    point_of(x, "x"), point_of(t, "t"), epsilon,
                    mask_vec.defined() ? mask_vec.reshape({mask_vec.numel()}) : Tensor()));
            },
            py::arg("x"), py::arg("t"), py::arg("epsilon"), py::arg("mask") = py::none(),
            "CORA's computeFGSMAttack: the points x (B, in) moved by epsilon along the sign of the "
            "gradient of the loss with derivative softmax(y) - t (B, out); mask: 1 moves a feature")
        // the pairs (x, N(x)) of a set, the input rows kept
        .def(
            "evaluate_with_input",
            [](const NeuralNetwork &nn, const py::object &X,
               const py::kwargs &kwargs) -> py::object {
                if (py::isinstance<PolyZonotope>(X))
                    return py::cast(
                        nn.evaluate_with_input(py::cast<PolyZonotope>(X), nn_options_of(kwargs)));
                return py::cast(
                    nn.evaluate_with_input(py::cast<Zonotope>(X), nn_options_of(kwargs)));
            },
            py::arg("X"),
            "The set of the pairs (x, N(x)) of a zonotope or polynomial zonotope X (keywords as "
            "evaluate)")
        // the approximation errors of the activations, and one step of refine on the orders
        .def(
            "approx_errors",
            [](const NeuralNetwork &nn, const PolyZonotope &X, const py::kwargs &kwargs) {
                return nn.approx_errors(X, nn_options_of(kwargs));
            },
            py::arg("X"),
            "Per layer, the radius of the approximation error of each neuron when X goes through "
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
            py::arg("orders") = std::vector<std::vector<int>>{},
            "CORA's getOrderPattern: the orders of the neurons of each refinable layer (orders: "
            "per layer none, one value or one per neuron); without orders, resetApproxOrder's")
        // a random dense network, the weights drawn again, and the weights cast
        .def_static(
            "random",
            [](int64_t inputs, int64_t outputs, int64_t layers, int64_t hidden,
               const std::string &activation, uint64_t seed) {
                RandomOptions o;
                o.inputs = inputs;
                o.outputs = outputs;
                o.layers = layers;
                o.hidden = hidden;
                o.activation = activation_of(activation);
                o.seed = seed;
                return NeuralNetwork::random(o);
            },
            py::arg("inputs") = 0, py::arg("outputs") = 0, py::arg("layers") = 0,
            py::arg("hidden") = 0, py::arg("activation") = "sigmoid", py::arg("seed") = 1,
            "CORA's generateRandom: a dense network of random layers (0: drawn as CORA draws it)")
        .def("init_weights", &NeuralNetwork::init_weights, py::arg("method") = "glorot",
             py::arg("seed") = 1, py::arg("layers") = std::vector<int64_t>{},
             "CORA's initWeights: the network with the dense layers' weights drawn again "
             "('glorot' or 'shi'), the biases 0; layers: 0-based, empty for all")
        // the weights in another dtype, and the gradients of a loss at batched zonotopes
        .def(
            "to",
            [](const NeuralNetwork &nn, const std::string &dtype, const std::string &device) {
                if (dtype != "float32" && dtype != "float64")
                    CORA_FAIL(Error::wrong_value, "to: dtype is 'float32' or 'float64'");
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
            py::arg("exact") = false,
            "CORA's backpropZonotopeBatch: the gradients at the input sets (c, G) of a loss with "
            "the gradients grad_c (B, m), grad_gen (B, q + errors, m) and grad_dr (B, m) at the "
            "output of evaluate_zonotope_batch; exact: through the lines' bounds, else held")
        .def("refinable_layers", &NeuralNetwork::refinable_layers,
             "The indices of the layers with a nonlinear activation (CORA's getRefinableLayers)")
        .def(
            "refine",
            [](const NeuralNetwork &nn, const py::object &orders,
               const std::vector<std::vector<double>> &heuristic, int max_order,
               const std::string &type, const std::string &heuristic_name, double gamma) {
                // the type and the heuristic by name
                RefineOptions options{.max_order = max_order, .gamma = gamma};
                if (type != "all" && type != "layer" && type != "neuron")
                    CORA_FAIL(Error::wrong_value,
                              "refine: type must be 'all', 'layer' or 'neuron'");
                options.type = type == "all"     ? RefineType::all
                               : type == "layer" ? RefineType::layer
                                                 : RefineType::neuron;
                if (heuristic_name != "approx_error" && heuristic_name != "layer_bias" &&
                    heuristic_name != "all")
                    CORA_FAIL(Error::wrong_value,
                              "refine: heuristic must be 'approx_error', 'layer_bias' or 'all'");
                options.heuristic = heuristic_name == "approx_error" ? RefineHeuristic::approx_error
                                    : heuristic_name == "layer_bias" ? RefineHeuristic::layer_bias
                                                                     : RefineHeuristic::all;
                return nn.refine(nn_orders_of(orders), heuristic, options);
            },
            py::arg("orders"), py::arg("heuristic"), py::arg("max_order") = 5,
            py::arg("type") = "layer", py::arg("heuristic_name") = "approx_error",
            py::arg("gamma") = 0.1,
            "The orders (one list per neuron for every layer) after one step of CORA's refine");

    // the neural network controlled system: reach, simulate and verify with keyword options
    py::class_<NeurNetContrSys>(m, "NeurNetContrSys",
                                "A NonlinearSys plant whose first inputs come from a neural "
                                "network that is sampled every dt.")
        .def(py::init<NonlinearSys, NeuralNetwork, double>(), py::arg("plant"), py::arg("nn"),
             py::arg("dt"))
        .def_property_readonly("dim", &NeurNetContrSys::dim, "The number of states of the plant")
        .def_property_readonly("dt", &NeurNetContrSys::dt, "The sampling time")
        // reach from a zonotope or a polynomial zonotope, with the options as keywords
        .def(
            "reach",
            [](const NeurNetContrSys &sys, const py::object &X0, double t_final,
               const py::kwargs &kwargs) -> py::object {
                const std::optional<Zonotope> U =
                    kwargs.contains("input_set") && !kwargs["input_set"].is_none()
                        ? std::optional<Zonotope>(py::cast<Zonotope>(kwargs["input_set"]))
                        : std::nullopt;
                const ClosedLoopOptions options = closed_loop_options(kwargs);
                const std::optional<TimedSpecification> spec = timed_specification(kwargs);
                if (py::isinstance<PolyZonotope>(X0))
                    return closed_loop_dict(
                        sys.reach(py::cast<PolyZonotope>(X0), U, t_final, options, spec));
                return closed_loop_dict(
                    sys.reach(py::cast<Zonotope>(X0), U, t_final, options, spec));
            },
            py::arg("initial_set"), py::arg("t_final"),
            // the keywords and the dict that comes back
            "reach(X0, t_final, time_step=dt, input_set=U, spec=Specification, spec_time=(t0, t1), "
            "taylor_terms=4, zonotope_order=50, tensor_order=2, ...): a dict of the sets over and "
            "at the steps (time_interval, time_point, time) and completed, violated, exploded")
        // runs with the output held over a control period
        .def(
            "simulate",
            [](const NeurNetContrSys &sys, const py::object &x0, double t_final, double time_step,
               const py::object &u) {
                const ClosedLoopTrajectories T = sys.simulate(
                    point_of(x0, "x0"),
                    u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "u")), t_final,
                    time_step);
                return py::make_tuple(py::cast(T.time), stack_time(T.x));
            },
            py::arg("x0"), py::arg("t_final"), py::arg("time_step"), py::arg("u") = py::none(),
            "The times and the states (steps + 1, N, n) of the runs from the rows x0 (N, n)")
        // CORA's verify: random runs, then the reach, and the verdict as a string
        .def(
            "verify",
            [](const NeurNetContrSys &sys, const py::object &X0, double t_final, int64_t points,
               cora::Rng &rng, const py::kwargs &kwargs) {
                const std::optional<Zonotope> U =
                    kwargs.contains("input_set") && !kwargs["input_set"].is_none()
                        ? std::optional<Zonotope>(py::cast<Zonotope>(kwargs["input_set"]))
                        : std::nullopt;
                const ClosedLoopOptions options = closed_loop_options(kwargs);
                const TimedSpecifications specs = timed_specifications(kwargs);
                // the specification is required, the verdict of either kind of start set
                if (specs.empty())
                    CORA_FAIL(Error::wrong_value,
                              "verify: give the specification as spec= or specs=");
                // the splitting of the initial set, then the verdict of either kind of start set
                VerifySplit split;
                if (kwargs.contains("split_depth"))
                    split.depth = py::cast<int>(kwargs["split_depth"]);
                if (kwargs.contains("split_threads"))
                    split.max_threads = py::cast<int>(kwargs["split_threads"]);
                // the sets of the closed loop are reached from the start set
                const ClosedLoopVerdict v = py::isinstance<PolyZonotope>(X0)
                                                ? sys.verify(py::cast<PolyZonotope>(X0), U, t_final,
                                                             options, specs, points, rng, split)
                                                : sys.verify(py::cast<Zonotope>(X0), U, t_final,
                                                             options, specs, points, rng, split);
                return v.verdict == Verdict::verified    ? "VERIFIED"
                       : v.verdict == Verdict::falsified ? "FALSIFIED"
                                                         : "UNKNOWN";
            },
            py::arg("initial_set"), py::arg("t_final"), py::arg("points"), py::arg("rng"),
            "verify(X0, t_final, points, rng, time_step=dt, spec=Specification, "
            "specs=[Specification | "
            "(Specification, (t0, t1))], split_depth=0, "
            "split_threads=8, poly_method='singh', ...): 'VERIFIED', 'FALSIFIED' or 'UNKNOWN' "
            "(CORA's verify with splitR0 = split_depth)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
