"""lowered - the cora.nn.NeuralNetwork of a lowered network (pairs and their activations)

The ONNX reader and the VNN-COMP front end lower a network to a list of layers and a list of
activation names, one per layer: a layer is a pair (W, b) or a dict of a convolution, a gather, an
affine map or a matrix ('W'), with the graph keys 'source' and 'residuals'. network_of turns them
into the layer list of cora.nn.NeuralNetwork: each layer as its class, followed by the class of its
activation (none for identity). Needs neither torch nor onnx.

Syntax:
          net = network_of(layers, activations)

Inputs:
          layers - the lowered layers, pairs (W, b) or dicts
          activations - one activation name per layer ('relu', 'sigmoid', ..., 'identity')

Outputs:
          net - the network, a cora.nn.NeuralNetwork

See also: cora.nn.onnx_network, cora.nn.verify
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #


def network_of(layers, activations):
    """The cora.nn.NeuralNetwork of a lowered network: each layer (a pair (W, b) or a dict of
    layers()) as its layer class, followed by the class of its activation (none for identity); the
    pairs keep their order, so the graph keys 'source' and 'residuals' number them as before."""
    import cora

    out = []
    for layer, activation in zip(layers, activations, strict=True):
        out.append(_layer_of(layer))
        if activation != "identity":
            out.append(_ACTIVATIONS[activation]())
    return cora.nn.NeuralNetwork(out)



# -----------------------------------------  AUXILIARY  ------------------------------------------ #


def _layer_of(layer):
    """The layer class of a lowered layer: a pair (W, b), or a dict of a convolution, a gather, an
    affine map or a matrix ('W'), with its graph keys 'source' and 'residuals'."""
    if not isinstance(layer, dict):
        return _cora_nn().Linear(layer[0], layer[1])
    out = _map_of(layer)
    if layer.get("source") is not None:
        out.source = int(layer["source"])
    if "residuals" in layer:
        out.residuals = [(int(r["source"]), None if r.get("map") is None else _map_of(r["map"]))
                         for r in layer["residuals"]]
    return out


def _map_of(d):
    """The linear map of a lowered layer (a pair or a dict) as its class."""
    nn = _cora_nn()
    if not isinstance(d, dict):
        return nn.Linear(d[0], d[1])
    conv = {k: tuple(d[k]) if k != "groups" else int(d[k])
            for k in ("stride", "dilation", "pads", "groups") if k in d}
    if "identity" in d:
        return nn.Identity(int(d["identity"]))
    if "elementwise_affine" in d:
        return nn.ElementwiseAffine(d["elementwise_affine"], d["offset"], int(d["inputs"]))
    if "batch_norm" in d:
        return nn.BatchNorm(d["batch_norm"], d["offset"], d["mean"], d["var"], list(d["input"]),
                            **({"epsilon": float(d["epsilon"])} if "epsilon" in d else {}))
    if "avg_pool2d" in d:
        return nn.AvgPool2d(tuple(d["avg_pool2d"]), list(d["input"]),
                            **{k: tuple(d[k]) for k in ("stride", "pads") if k in d})
    if "lip_constr_linear" in d:
        return nn.LipConstrLinear(d["lip_constr_linear"], d["bias"], float(d.get("lambda", 1.0)))
    if "W" in d:
        return nn.Linear(d["W"], d["bias"])
    if "gather" in d:
        return nn.Gather(list(d["gather"]), int(d["inputs"]), d["bias"], d.get("scale"))
    if "conv_transpose2d" in d:
        return nn.ConvTranspose2d(d["conv_transpose2d"], d["bias"], list(d["output"]), **conv)
    return nn.Conv2d(d["conv2d"], d["bias"], list(d["input"]), **conv)


def _cora_nn():
    """The module cora.nn (imported late: cora imports this module)."""
    import cora

    return cora.nn


_ACTIVATIONS = {name: (lambda cls=cls: getattr(_cora_nn(), cls)()) for name, cls in {
    "relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh", "square": "Square", "sign": "Sign",
    "exp": "Exp", "reciprocal": "Reciprocal", "product": "Product", "floor": "Floor",
    "cube": "Cube", "inverse": "Inverse", "sin": "Sin", "cos": "Cos", "softplus": "Softplus",
    "root": "Root", "inv_sqrt_root": "InvSqrtRoot", "group_sort": "GroupSort"}.items()}

# ----------------------------------------  END OF CODE  ----------------------------------------- #
