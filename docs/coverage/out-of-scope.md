# Out of scope

CORA methods CORA.cpp does not port, one row each with its reason (`group/class/method`). The
coverage tables count them separately; a method that a source tags cannot be listed.

| Row | Reason |
|---|---|
| `contSet/contSet/initEmptySet` | deprecated in CORA: replaced by contSet.empty |
| `contSet/contSet/isConHyperplane` | deprecated in CORA: replaced by representsa(S,'conHyperplane') |
| `contSet/contSet/isHyperplane` | deprecated in CORA: replaced by representsa(S,'hyperplane') |
| `contSet/contSet/isInterval` | deprecated in CORA: replaced by representsa(S,'interval') |
| `contSet/contSet/isParallelotope` | deprecated in CORA: replaced by representsa(S,'parallelotope') |
| `contSet/contSet/isPolytope` | deprecated in CORA: replaced by representsa(S,'polytope') |
| `contSet/contSet/isZero` | deprecated in CORA: replaced by representsa(S,'origin') |
| `contSet/contSet/isZonotope` | deprecated in CORA: replaced by representsa(S,'zonotope') |
| `contSet/contSet/isempty` | deprecated in CORA: replaced by representsa(S,'emptySet') |
| `contSet/contSet/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a set is a value in C++ and Python, so the copy constructor copies it |
| `contSet/contSet/double` | MATLAB plumbing: converts the numeric properties of the object to double precision; a set holds its numbers in the dtype of its tensors (`Tensor::to`), the backend of the set decides |
| `contSet/contSet/emptySet` | an abstract method that raises `CORA:noops`: no CORA class defines a conversion to the empty set; CORA.cpp's `EmptySet(n)` and `representsa("emptySet")` are what code uses |
| `contSet/contSet/full` | MATLAB plumbing: converts the numeric properties of the object to full matrices; storage is the business of the tensor backend |
| `contSet/contSet/fullspace` | an abstract method that raises `CORA:noops`: no CORA class defines a conversion to the whole space; CORA.cpp's `Fullspace(n)` and `representsa("fullspace")` are what code uses |
| `contSet/contSet/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a set of CORA.cpp always has its fields, and the empty set is asked with `representsa("emptySet")` |
| `contSet/capsule/and_` | the capsule's own method only hands a set of lower precedence over to that set's `and_` and raises `CORA:noops` for every other pair: `intersect(C, S)` does the same from the registry of pairs |
| `contSet/levelSet/convHull` | only hands a set of lower precedence over to that set's `convHull` and raises `CORA:noops` for every other pair: `convex_hull(ls, S)` does the same from the registry of pairs |
| `contSet/polytope/setVertices` | writes the vertex representation into an existing MATLAB handle object: a `Polytope` is a value, `Polytope(V)` builds it from its vertices |
| `contSet/capsule/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `Capsule` is a value, so the copy constructor copies it |
| `contSet/conZonotope/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `ConZonotope` is a value, so the copy constructor copies it |
| `contSet/emptySet/copy` | MATLAB plumbing for dynamic dispatch on handle objects: an `EmptySet` is a value, so the copy constructor copies it |
| `contSet/fullspace/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `Fullspace` is a value, so the copy constructor copies it |
| `contSet/interval/copy` | MATLAB plumbing for dynamic dispatch on handle objects: an `Interval` is a value, so the copy constructor copies it |
| `contSet/levelSet/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `LevelSet` is a value, so the copy constructor copies it |
| `contSet/polytope/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `Polytope` is a value, so the copy constructor copies it |
| `contSet/zonoBundle/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `ZonoBundle` is a value, so the copy constructor copies it |
| `contSet/capsule/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `Capsule` always has a center, a generator and a radius of its dimension, and the empty set is asked with `is_empty()` |
| `contSet/conZonotope/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `ConZonotope` always has a center and constraints of its dimension, and the empty set is asked with `representsa("emptySet")` |
| `contSet/emptySet/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: an `EmptySet` is a set of a dimension, not an object without fields, and CORA answers false here, and the empty set is asked with `is_empty()` |
| `contSet/fullspace/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `Fullspace` always has its dimension, `dim()`, and the empty set is asked with `dim()` |
| `contSet/interval/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: an `Interval` always has its bounds, and the empty set is asked with `is_empty()` |
| `contSet/levelSet/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `LevelSet` always has its constraints (the constructor refuses none), and the empty set is asked with `representsa("emptySet")` |
| `contSet/polygon/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `Polygon` without vertices is the empty set, and the empty set is asked with `representsa("emptySet")` |
| `contSet/zonoBundle/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `ZonoBundle` always has its zonotopes, and the empty set is asked with `representsa("emptySet")` |
| `contSet/contSet/affine` | the base class's conversion only raises `CORA:noops`: a class without the conversion has no member `affine` |
| `contSet/contSet/levelSet` | the base class's conversion only raises `CORA:noops`: a class without the conversion has no member for it |
| `contSet/interval/issparse` | the bounds of an `Interval` are dense tensors on every backend; there is no sparse interval to ask about |
| `contSet/fullspace/eventFcn` | the event function of MATLAB's ODE solver in simulate; CORA.cpp's simulate finds where a run leaves a region by testing its points and bisection (`priv_simulate_runs`) |
| `contSet/levelSet/eventFcn` | the event function of MATLAB's ODE solver in simulate; CORA.cpp's simulate finds where a run leaves a region by testing its points and bisection (`priv_simulate_runs`) |
| `contSet/polytope/eventFcn` | the event function of MATLAB's ODE solver in simulate; CORA.cpp's simulate finds where a run leaves a region by testing its points and bisection (`priv_simulate_runs`) |
| `contSet/contSet/recompose` | returns `S.copy()`: the base method of the sets that CORA splits into blocks (`decompose`) and puts together again; no CORA.cpp class keeps a block structure, and a copy is the copy constructor |
| `contSet/contSet/single` | MATLAB plumbing: converts the numeric properties of the object to single precision; the dtype of a set is that of its tensors (`Tensor::to`) |
| `contSet/contSet/sparse` | MATLAB plumbing: converts the numeric properties of the object to sparse matrices; storage is the business of the tensor backend |
| `contSet/polygon/simplify` | deprecated in CORA: replaced by compact(polygon,'douglasPeucker',tol) |
| `contSet/conZonotope/deleteZeros` | deprecated in CORA: replaced by compact(cZ,'zeros') |
| `contSet/polyZonotope/deleteZeros` | deprecated in CORA: replaced by compact(pZ,'zeros') |
| `contSet/zonotope/deleteZeros` | deprecated in CORA: replaced by compact(Z,'zeros') |
| `contSet/polyZonotope/and_` | CORA's `and_` of a polynomial zonotope only hands the pair to the other set when it has a higher precedence and otherwise raises `CORA:noExactAlg`: the intersection lives in `ConPolyZono::intersect` (and `LevelSet::intersect` for a level set), and CORALean marks the row out of scope |
| `contSet/polyZonotope/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `PolyZonotope` is a value, so the copy constructor copies it |
| `contSet/polyZonotope/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `PolyZonotope` always has a center of its dimension, and the empty set is asked with `representsa("emptySet")` |
| `contSet/polyZonotope/print` | prints MATLAB code that rebuilds the object: CORA.cpp's text output is `display` and the JSON record (`record`), which rebuild it in C++ and Python |
| `contSet/conPolyZono/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `ConPolyZono` is a value, so the copy constructor copies it |
| `contSet/conPolyZono/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `ConPolyZono` always has a center of its dimension, and the empty set is asked with `representsa("emptySet")` |
| `contSet/zonotope/copy` | MATLAB plumbing for dynamic dispatch on handle objects: a `Zonotope` is a value, so the copy constructor copies it |
| `contSet/zonotope/empty` | CORA's empty zonotope has no generators and no center (`zonotope(zeros(n,0))`); a `Zonotope` always has a center, and the empty set is `EmptySet` |
| `contSet/zonotope/full` | converts the sparse center and generators of the object to full matrices: CORA.cpp zonotopes are dense tensors |
| `contSet/zonotope/sparse` | converts the center and generators of the object to sparse matrices: CORA.cpp keeps dense tensors (a sparse generator matrix is `SparseMatrix`, which no zonotope uses) |
| `contSet/zonotope/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `Zonotope` always has a center of its dimension, and the empty set is `EmptySet` |
| `contSet/zonotope/quadMap_parallel` | the `parfor` form of quadMap for the MATLAB Parallel Computing Toolbox: `quad_map` is the one implementation, parallelism is the backend's job |
| `contSet/zonotope/deleteAligned` | deprecated in CORA: replaced by compact(Z,'aligned') |
| `contSet/ellipsoid/copy` | MATLAB plumbing for dynamic dispatch on handle objects: an `Ellipsoid` is a value, so the copy constructor copies it |
| `contSet/ellipsoid/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: an `Ellipsoid` always has a center and a shape matrix of its dimension, and the empty set is asked with `is_empty()` |
| `contSet/taylm/isemptyobject` | MATLAB plumbing of the `taylm` object array: a Taylm is one scalar model, never an empty object |
| `contSet/taylm/set` | sets the MATLAB properties `max_order`, `opt_method`, `eps` and `tolerance` of the object: a Taylm keeps only its order, fixed at construction, and the bounding method and its precision are arguments of `interval` |
| `contSet/taylm/setName` | names the variable of a model: the variables of a Taylm are positions (`Expr::var(i)` in `get_syms`), not names |
| `contSet/taylm/subsasgn` | MATLAB indexing into the `taylm` object array: a vector of models is a `std::vector<Taylm>` (a Python list) |
| `contSet/taylm/subsref` | MATLAB indexing into the `taylm` object array: a vector of models is a `std::vector<Taylm>` (a Python list) |
| `contSet/taylm/priv_hashFunction` | part of CORA's matrix of monomials (the degree as a first column, for sorting): the terms of a Taylm are a map from the exponents to the coefficients |
| `contSet/taylm/priv_rescale_dim` | matches the variables of two models by their names and joins the exponent matrices: the variables of a Taylm are positions (see `setName`), and models over different numbers of variables are refused (`dimension_mismatch`); `from_zonotope_and_box` builds state and input over the same variables |
| `contDynamics/linParamSys/preReach` | dead code: it calls `priv_mappingMatrix` without its third argument and always fails, and nothing calls it; `init_reach` computes the mappings of the step |
| `contDynamics/linParamSys/postReach` | dead code: it reads what `preReach` stores, which always fails, and nothing calls it; `post` is the step |
| `contSet/zoo/subsasgn` | MATLAB indexing into the `zoo` object array: a vector of zoos is a `std::vector<Zoo>` (a Python list) |
| `contSet/zoo/subsref` | MATLAB indexing into the `zoo` object array: a vector of zoos is a `std::vector<Zoo>` (a Python list) |
| `contSet/contSet/probZonotope` | the base class's conversion only raises `CORA:noops`: no set class converts to a probabilistic zonotope, and CORA.cpp's `ProbZonotope` is built from a zonotope and generators or a covariance |
| `contSet/spectraShadow/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `SpectraShadow` always has its matrices, center and generators, and `SpectraShadow::empty` is the empty set |
| `contSet/probZonotope/isemptyobject` | a probabilistic zonotope is a family of laws, not a set of points, and has no empty object: its means are a zonotope of dimension n >= 1 (the constructor refuses others), so the MATLAB emptiness test of the fields has nothing to ask |
| `contSet/probZonotope/probReduce` | reduces CORA's stored probabilistic generators g to n of them through the covariance; CORA.cpp stores the covariance itself and derives its n generators (`ProbZonotope::generators`), so the reduction is the identity, as CORALean's float definition `ProbZonotope.probReduce` |
| `nn/layers/instantiateFromString` | MATLAB string-to-layer dispatch for the legacy constructors; CORA.cpp builds the layer classes directly (and the Python front end lowers networks through `cora.OnnxNetwork.load`) |
| `nn/layers/nnActLayerFromHandle` | activation layer from a MATLAB function handle: its derivatives come from MATLAB symbolic differentiation of the handle, which CORA.cpp does not have; CORA.cpp has the activations it is used for as their own layers (`Activation::sin`, `Activation::cos`, and the GroupSort layer) |
| `nn/layers/nnGCNLayer` | graph-neural-network layer on MATLAB graph objects: CORA.cpp ports no GNN |
| `nn/layers/nnGNNGlobalPoolingLayer` | graph-neural-network layer on MATLAB graph objects: CORA.cpp ports no GNN |
| `nn/layers/nnGNNLayer` | abstract base of the graph-neural-network layers: CORA.cpp ports no GNN |
| `nn/layers/nnGNNLinearLayer` | graph-neural-network layer on MATLAB graph objects: CORA.cpp ports no GNN |
| `nn/layers/nnGNNProjectionLayer` | graph-neural-network layer on MATLAB graph objects: CORA.cpp ports no GNN |
| `nn/layers/nnVisualizationLayer` | plotting layer of the MATLAB visualization tools: display only |
| `nn/neuralNetwork/addVisualizationLayers` | inserts plotting layers: display only |
| `nn/neuralNetwork/clearVisualizationLayerPlots` | clears MATLAB figures: display only |
| `nn/neuralNetwork/convertDLToolboxNetwork` | converts a MATLAB Deep Learning Toolbox network; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` instead |
| `nn/neuralNetwork/convertToDLToolboxNetwork` | converts to a MATLAB Deep Learning Toolbox network; CORA.cpp exports no networks (it loads them with `cora.OnnxNetwork.load`) |
| `nn/neuralNetwork/enumerateLayers` | assigns running layer ids for the MATLAB bookkeeping of derivative caches: plumbing, CORA.cpp indexes its layers directly |
| `nn/neuralNetwork/exportAsJSON` | writer of a MATLAB-specific JSON format; CORA.cpp exports no networks (it loads them with `cora.OnnxNetwork.load`) |
| `nn/neuralNetwork/exportAsStruct` | writer to a MATLAB struct; CORA.cpp exports no networks |
| `nn/neuralNetwork/exportNetworkAsCellArray` | writer to MATLAB cell arrays; CORA.cpp exports no networks |
| `nn/neuralNetwork/exportONNXNetwork` | writer through the MATLAB Deep Learning Toolbox; CORA.cpp exports no networks (it loads them with `cora.OnnxNetwork.load`) |
| `nn/neuralNetwork/generateFromString` | MATLAB string-to-network constructor for the legacy layer names; CORA.cpp builds the layer classes directly |
| `nn/neuralNetwork/getFromCellArray` | legacy constructor from MATLAB cell arrays of weights and biases; CORA.cpp's NeuralNetwork takes its layers directly |
| `nn/neuralNetwork/getNumMessagePassingSteps` | counts GNN message-passing layers: CORA.cpp ports no GNN |
| `nn/neuralNetwork/importFromJSON` | reader of a MATLAB-specific JSON format; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/importFromStruct` | reader of a MATLAB struct; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/nonlinearSysDT` | a network as a discrete-time system with inputs on its biases: nothing in CORA or CORA.cpp uses it |
| `nn/neuralNetwork/readGNNdata` | reader of GNN datasets: CORA.cpp ports no GNN |
| `nn/neuralNetwork/readGNNetwork` | reader of GNN networks: CORA.cpp ports no GNN |
| `nn/neuralNetwork/readGNNnetwork` | reader of GNN networks: CORA.cpp ports no GNN |
| `nn/neuralNetwork/readJSONNetwork` | reader of a MATLAB-specific JSON format; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/readNNetNetwork` | reader of the .nnet format; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` (the benchmarks read theirs through `bench::load_network`) |
| `nn/neuralNetwork/readNetwork` | dispatches on the file extension to the MATLAB readers; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/readONNXNetwork` | reader through the MATLAB Deep Learning Toolbox; CORA.cpp loads ONNX files with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/readSherlockNetwork` | reader of the Sherlock text format; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/readYMLNetwork` | reader of the YML format; CORA.cpp's Python front end loads networks with `cora.OnnxNetwork.load` |
| `nn/neuralNetwork/reduceGNNForNode` | reduces a GNN to the neighborhood of a node of a MATLAB graph: CORA.cpp ports no GNN |
| `nn/neuralNetwork/reset` | clears the MATLAB-side caches of the layers (stored bounds and derivative handles): plumbing, CORA.cpp keeps no such caches |
| `nn/neuralNetwork/resetBounds` | clears the MATLAB-side stored bounds of the layers: plumbing, CORA.cpp keeps no such state |
| `nn/neuralNetwork/resetGNN` | resets GNN layer state: CORA.cpp ports no GNN |
| `nn/neuralNetwork/setInputSize` | sets the MATLAB-side input size used by the visualization and GNN layers: plumbing |
| `nn/neuralNetwork/visLossLandscape` | plots a loss landscape: display only |
| `specification/specification/plotOverTime` | plots the bounds of a specification over time in MATLAB, a time axis with the bounds of one dimension per time interval; the plotting module of CORA.cpp draws regions of the state space (`plot(fig, spec)`), not time series |
| `specification/onlineReachSetAnalyzer/plot` | plots the tree of nodes of the analyzer as a MATLAB digraph; the nodes, their children and their signals are what `nodes()` and `OnlineAnalyzerNode::to_string` give |
| `specification/stl/subsref` | MATLAB indexing plumbing of the class `stl` (`phi.lhs`, `phi(i)`); the parts of a formula are the accessors of `Stl` |
| `others/matZonotope/subsref` | MATLAB indexing of a matrix zonotope (`matZ(i)`, `matZ(rows, :)`, `matZ(:, cols)`, `matZ(rows, cols)`): the entries are those of the tensors `center()` and `generators()`, which are indexed and given to `Zonotope::matrix` again |
| `others/intervalMatrix/subsref` | MATLAB indexing of an interval matrix (`I(rows, cols)` and its properties): the entries are those of the tensors `inf()` and `sup()`, which are indexed and given to `Interval::matrix` again |
| `others/matZonotope/replaceId` | replaces identifiers of the generators, which a CORA `matZonotope` does not have (`mZ.id` fails on every call, CORALean's `Zonotope.replaceIdMat_cora_counterexample`); a `Zonotope` has no identifiers either |
| `others/matrixSet/matrixSet` | the constructor of MATLAB's abstract base class of the matrix sets: CORA.cpp's matrix sets are `Interval`, `Zonotope` and `Polytope` |
| `others/matrixSet/getPrintSetInfo` | the base method only raises `CORA:noops`; every class has its own (`display`) |
| `specification/pointSegmentSignal/plot` | plots the signal over time in MATLAB; the values and time points are what `time_points` and `values` give, and the plotting module of CORA.cpp draws sets, not signals |
| `specification/kleeneSignal/plot` | plots the signal over time in MATLAB; the values and time points are what `time_points` and `values` give, and the plotting module of CORA.cpp draws sets, not signals |
| `specification/fourValuedSignal/plot` | plots the signal over time in MATLAB; the values and time points are what `time_points` and `values` give, and the plotting module of CORA.cpp draws sets, not signals |
| `specification/finiteSignal/plot` | plots the signal over time in MATLAB; the values and time points are what `time_points` and `values` give, and the plotting module of CORA.cpp draws sets, not signals |
| `specification/tentativeKleeneSignal/plot` | plots the signal over time in MATLAB; the values and time points are what `time_points` and `values` give, and the plotting module of CORA.cpp draws sets, not signals |
| `specification/kleeneSignal/plotSig` | the MATLAB helper of `plot` that turns the signal into the Boolean signals it draws (`plot` is not ported) |
| `specification/fourValuedSignal/plotSig` | the MATLAB helper of `plot` that turns the signal into the Boolean signals it draws (`plot` is not ported) |
| `specification/logicSignal/plot` | an abstract method of the MATLAB base class, implemented by the plots of its subclasses (not ported) |
| `specification/logicSignal/and_` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `specification/logicSignal/at` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `specification/logicSignal/combine` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `specification/logicSignal/not` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `specification/logicSignal/or_` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `others/markovchain/set` | sets the property `field` of the MATLAB object: the partition of a `MarkovChain` is an argument of its constructor; CORA's one use (`carReach_reach`) sets the same partition again |
| `others/simulation/priv_normalize` | scales a probability vector by the sum of another; no function of CORA calls it |
| `others/simulation/priv_reachableSet` | the cells that the two extreme drivers reach, which `priv_singleStepDriving` uses to drop the others and rescale; the steps of `simulateOptimized`, which CORA.cpp follows, drop none |
| `specification/logicSignal/set` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `specification/logicSignal/until` | an abstract method of the MATLAB base class `logicSignal`; CORA.cpp's one template `PointSegmentSignal<V>` implements it for every value type, tagged at the rows of `pointSegmentSignal`, `kleeneSignal` and `fourValuedSignal` |
| `hybridDynamics/abstractReset/abstractReset` | MATLAB's abstract superclass of the resets; CORA.cpp's `Reset` is the `std::variant` of `LinearReset` and `NonlinearReset` |
| `hybridDynamics/abstractReset/eq` | the operator of MATLAB's abstract superclass of the resets, which CORA.cpp does not have (`Reset` is a `std::variant`) |
| `hybridDynamics/abstractReset/isequal` | the comparison of MATLAB's abstract superclass of the resets, which CORA.cpp does not have (`Reset` is a `std::variant`) |
| `hybridDynamics/abstractReset/ne` | the operator of MATLAB's abstract superclass of the resets, which CORA.cpp does not have (`Reset` is a `std::variant`) |
| `hybridDynamics/hybridDynamics/hybridDynamics` | MATLAB's abstract superclass of the automata; `HybridAutomaton` and `ParallelHybridAutomaton` are classes of their own |
| `hybridDynamics/hybridAutomaton/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `HybridAutomaton` always has its locations (the constructor checks them) |
| `hybridDynamics/parallelHybridAutomaton/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `ParallelHybridAutomaton` always has its components (the constructor checks them) |
| `hybridDynamics/location/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `Location` always has its invariant and flow (the constructor checks them) |
| `hybridDynamics/transition/isemptyobject` | MATLAB plumbing that tests whether the fields of the object are empty: a `Transition` always has its guard, reset and target (the constructor checks them) |
| `hybridDynamics/hybridAutomaton/viewGraph` | MATLAB's plot of the graph of the locations and transitions; CORA.cpp's plots are of sets and trajectories |
| `hybridDynamics/location/eventFcn` | the event function of MATLAB's ODE solver in simulate; CORA.cpp's simulate finds where a run leaves the invariant by bisection (`priv_simulate_runs`) |
| `hybridDynamics/transition/eventFcn` | the event function of MATLAB's ODE solver in simulate; CORA.cpp's simulate tests the guards at the point where a run leaves the invariant (`priv_simulate_runs`) |
| `hybridDynamics/location/adaptOptions` | MATLAB plumbing that copies the options of one location; `alg::HybridStandard` holds one step size or one per location, and the flow algorithm fits the class of each flow |
| `hybridDynamics/location/priv_indexList` | the bookkeeping of the equations of the invariant and the guards for the ODE events of simulate (see `location/eventFcn`) |
| `hybridDynamics/transition/convGuard` | converts a guard for the guard methods `polytope` and `conZonotope`; CORA.cpp's guard methods take the polytope guard as it is (`ConZonotope::cut` works on its rows) |
| `hybridDynamics/transition/guard2polytope` | converts an interval or other guard to a polytope; CORA.cpp's `Transition` stores an interval guard as its polytope when it is built, and a level set stays a level set |
| `hybridDynamics/hybridAutomaton/priv_isFinalLocation` | the membership of the location in `final_locations`, a test inline in the location reach (`priv_location_reach`) |
| `hybridDynamics/hybridAutomaton/derivatives` | the derivative files of the nonlinear flows and resets, which CORA writes before reach; CORA.cpp derives a `NonlinearSys` and a `NonlinearReset` symbolically when it is built (`Expr::diff`, the row `contDynamics/contDynamics/derivatives`) |
| `hybridDynamics/hybridAutomaton/priv_flowDerivatives` | the derivative files of the nonlinear flows and resets, which CORA writes before reach; CORA.cpp derives a `NonlinearSys` and a `NonlinearReset` symbolically when it is built (`Expr::diff`, the row `contDynamics/contDynamics/derivatives`) |
| `hybridDynamics/location/derivatives` | the derivative files of the nonlinear flows and resets, which CORA writes before reach; CORA.cpp derives a `NonlinearSys` and a `NonlinearReset` symbolically when it is built (`Expr::diff`, the row `contDynamics/contDynamics/derivatives`) |
| `hybridDynamics/transition/derivatives` | the derivative files of the nonlinear flows and resets, which CORA writes before reach; CORA.cpp derives a `NonlinearSys` and a `NonlinearReset` symbolically when it is built (`Expr::diff`, the row `contDynamics/contDynamics/derivatives`) |
| `hybridDynamics/parallelHybridAutomaton/priv_derivatives` | the derivative files of the nonlinear flows and resets, which CORA writes before reach; CORA.cpp derives a `NonlinearSys` and a `NonlinearReset` symbolically when it is built (`Expr::diff`, the row `contDynamics/contDynamics/derivatives`); the merged flows and resets of a location product are built as such |
| `contDynamics/nonlinearSys/taylor` | does not run in CORA: it reads `sys.nrOfDims` of an undefined `sys` (MATLAB R2024b: "Unable to resolve the name 'sys.nrOfDims'"); it would only write an M-file of the Taylor polynomials, and CORA.cpp derives its expressions in memory |
| `others/powerSystem2cora/priv_createFileFromFunction` | writes the equations of the grid into MATLAB files: `power_system2cora` builds the system in memory |
| `contDynamics/contDynamics/isemptyobject` | MATLAB plumbing of object arrays (a system of no states): a system of CORA.cpp always has its dimension, `dim()` |
| `contDynamics/contDynamics/isequal` | the base method compares only the name and the numbers of states, inputs and outputs: each class of CORA.cpp compares all its fields (`LinearSys::isequal`) |
| `contDynamics/contDynamics/symVariables` | builds the MATLAB symbolic vectors `x`, `u`, `y`, `o`, `p` of the Symbolic Math Toolbox: the variables of an `Expr` are positions (`Expr::var(i)`), with no names |
| `contDynamics/contDynamics/priv_checkTensorRecomputation` | decides whether the generated MATLAB files of the derivatives in the models folder must be written again: CORA.cpp derives the expressions in memory and writes no files |
| `contDynamics/nonlinDASys/priv_linError` | called nowhere: `linReach` of `nonlinDASys` takes `priv_linError_mixed_noInt` (its call is a comment) |
| `contDynamics/contDynamics/priv_reportReachError` | MATLAB plumbing: prints a message and returns the sets computed so far; CORA.cpp raises `Error::reach_set_explosion`, and the steps of an algorithm (`alg.start`) give the sets before the step that fails |
| `contDynamics/contDynamics/priv_linError` | called nowhere in CORA (dead code): the linearization error of `linReach` is `priv_abstrerr_lin` |
| `contDynamics/linearSys/full` | a storage conversion: a LinearSys holds A dense or as a SparseMatrix from its construction (the constructor of the other form), and B and C are dense tensors, so no operation converts the matrices |
| `contDynamics/linearSys/sparse` | a storage conversion: see `contDynamics/linearSys/full`; build the system from a SparseMatrix to get a sparse A |
| `contDynamics/linearSys/priv_checkSpecification` | CORA's reach checks the specification after every step and stops at the first violation; CORA.cpp's reach has no specification option, the specification is checked on the finished sets by `Specification::check`, and `verify` decides it |
| `others/spaceex2cora/replaceImagVarnames` | MATLAB reads the names i and j as the imaginary unit; the formula parser of CORA.cpp has no complex numbers, so a variable may have these names |
| `others/spaceex2cora/printDynamicsFile` | writes a MATLAB file with a nonlinear function: spaceex2cora returns the finished system and generates no file |
| `others/spaceex2cora/printMatrixConverter` | prints a matrix as MATLAB code for the generated file: spaceex2cora generates no file |
| `others/road/intersectionAlexander` | cannot run: reads `fArray.table` and `fArray.disc`, which no function of CORA produces (MATLAB R2024b with the database of `intersectionDatabase`: `Unrecognized field name "table"`) |
| `others/ProbOccupancyPrediction/plotIntersectionCombinations` | cannot run: an illustration without inputs or outputs that calls a function CORA does not have (`Undefined function 'relativeGridPoints'`) |
| `others/ProbOccupancyPrediction/start_intersectionDatabase` | a script that sets fixed parameters, calls `intersectionDatabase` and opens a save dialog; its parameters are the defaults of `IntersectionParameters` |

## Not comparable with CORALean

CORA methods that CORA.cpp implements but that CORALean will not formalize, one row each with its
reason. Their status stays as their tags give it; the benchmark report (`benchmarks.py`) leaves them
out of the bit-exact numerator and denominator, as it does the rows that CORALean marks out of scope.

| Row | Reason |
|---|---|
| `contDynamics/nonlinearSys/simulate` | numerical ODE integration (ode45-like) with no set to compare: CORALean has no ODE solver, and marks `contDynamics/contDynamics/simulateRandom` out of scope |
| `contSet/polyZonotope/fhandle` | the polynomial as `tensor::Expr` expressions of the factors: an expression tree with no set to compare, and CORALean marks the row out of scope |
| `contSet/polyZonotope/jacobianHandle` | the Jacobian as `tensor::Expr` expressions (exact derivatives of the polynomial): no set to compare, and CORALean marks the row out of scope |
| `contSet/polyZonotope/hessianHandle` | the Hessian as `tensor::Expr` expressions: no set to compare, and CORALean marks the row out of scope |
| `contSet/polyZonotope/generateRandom` | random sets drawn from CORA.cpp's `Rng`, not MATLAB's generator: there are no shared values to compare, and CORALean marks the row out of scope |
| `contDynamics/neurNetContrSys/simulate` | numerical ODE integration of the closed loop with no set to compare: CORALean has no ODE solver (only the theorem that a simulation lies in the reachable set), and marks `contDynamics/contDynamics/simulateRandom` out of scope |
| `contSet/polygon/and_` | CORALean's float `Polygon.and` is the box of each pair of pieces' boxes, an outer set; CORA.cpp clips the convex pieces exactly (Sutherland-Hodgman), checked by its defining properties (docs/oracle-requests.md, "Polygons") |
| `contSet/polygon/center` | CORALean's centroid `Polygon.regionCenter` is real and noncomputable, without a float definition; CORA.cpp computes the centroid of the disjoint parts |
| `contSet/polygon/mldivide` | as `subtract`: CORALean's float `Polygon.mldivide` cuts the pieces to boxes; CORA.cpp clips them exactly |
| `contSet/polygon/subtract` | CORALean's float `Polygon.subtract` cuts the pieces to boxes, an outer set; CORA.cpp subtracts the convex pieces exactly, one part per edge |
| `contSet/polygon/triangulation` | CORALean's float `Polygon.triangulation` lists every vertex triple of every piece, a cover with overlaps; CORA.cpp returns the fans of the disjoint parts |
| `contSet/polygon/vertices_` | CORALean's `Polygon.vertices` are the stored vertices of the pieces, CORA.cpp's the counter-clockwise outline of every piece (what plot unites); the stored vertices are compared through `splitIntoConvexSets` |
| `contSet/polygon/volume_` | CORALean's float `Polygon.volume` is the area of the box, an upper bound; CORA.cpp sums the areas of the pieces made disjoint by clipping |
| `contSet/contSet/plus` | the abstract class's sum dispatches on the operand classes and constructs nothing of its own: CORALean has the sums of the concrete sets, and no operation of the base class to compare |
| `nn/neuralNetwork/copyNeuralNetwork` | the copy constructor: a network is a value in CORA.cpp, so a copy computes nothing and there is no operation to compare |
