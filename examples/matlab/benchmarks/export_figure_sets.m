function export_figure_sets(varargin)
% export_figure_sets - writes MATLAB CORA's reachable sets of CartPole, Docking and Double Pendulum
%
% The sets of the paper's figure that compares CORA++ with CORA on three AINNCS instances: each
% instance with the settings of its example script (examples/contDynamics/neurNetContrSys/
% example_neuralNet_reach_12_cartPole.m, _10_spacecraftDocking.m, _05_doublePendulum_lessRobust.m;
% CartPole with the script's initial set, 0.4 times the radius of the specification's), CORA's
% CHECKS_ENABLED shadowed to false. One CSV per instance, as CORACPP_BENCHMARK_SETS writes them:
% per set over a step the line 'set,0,t0,t1,inf...,sup...' (its interval), then the verdict as
% 'result,<text>'.
%
% Syntax:
%    export_figure_sets()
%    export_figure_sets('coraRoot', coraRoot, 'folder', folder, 'only', {'cartpole'})
%
% Inputs:
%    coraRoot - (optional) MATLAB CORA folder, default: environment variable CORA_ROOT
%    folder - (optional) output folder, default: the current folder
%    only - (optional) cell array of the instances: cartpole, docking, double_pendulum,
%           double_pendulum_reach (its reach on to t = 0.2, past the violation)

% Authors:       Claude Opus 5.5
% Written:       10-December-2026
% Last update:   10-December-2026
% Reviewed:      ---

% CORA authors: Tobias Ladner
% CORA: examples/contDynamics/neurNetContrSys/example_neuralNet_reach_*.m

% ------------------------------ BEGIN CODE -------------------------------

p = inputParser;
addParameter(p, 'coraRoot', getenv('CORA_ROOT'));
addParameter(p, 'folder', pwd);
addParameter(p, 'only', {'cartpole', 'docking', 'double_pendulum'});
parse(p, varargin{:});
if ~isfolder(p.Results.coraRoot)
    error('benchmarks:noCora', 'Pass coraRoot or set CORA_ROOT to the MATLAB CORA folder.');
end
paths = strsplit(genpath(p.Results.coraRoot), pathsep);
addpath(paths{~contains(paths, [filesep '.git']) & ~cellfun(@isempty, paths)});
% CHECKS_ENABLED off, as the README's MATLAB times
shadow = tempname;
mkdir(shadow);
fid = fopen(fullfile(shadow, 'CHECKS_ENABLED.m'), 'w');
fprintf(fid, 'function res = CHECKS_ENABLED()\nres = false;\nend\n');
fclose(fid);
addpath(shadow);

% the instances
for name = p.Results.only
    switch name{1}
        case 'cartpole'
            [R, res] = aux_cartpole();
        case 'docking'
            [R, res] = aux_docking();
        case 'double_pendulum'
            [R, res] = aux_double_pendulum(false);
        case 'double_pendulum_reach'
            [R, res] = aux_double_pendulum(true);
    end
    aux_write(fullfile(p.Results.folder, [name{1} '.csv']), R, res, strcmp(name{1}, 'docking'));
    disp([name{1} ': ' res]);
end

end


% Auxiliary functions -----------------------------------------------------

function [R, res] = aux_cartpole()
    % example_neuralNet_reach_12_cartPole.m
    params.tFinal = 10;
    params.R0 = polyZonotope(enlarge(interval([-0.1; -0.05; -0.1; -0.05], [0.1; 0.05; 0.1; 0.05]), 0.4));
    options.timeStep = 0.02;
    options.alg = 'lin';
    options.tensorOrder = 2;
    options.taylorTerms = 1;
    options.zonotopeOrder = 50;
    options.nn = struct();
    options.nn.poly_method = "regression";
    f = @(x, u) [x(2); 2*u(1); x(4); (0.08*0.41*(9.8*sin(x(3))-2*u(1)*cos(x(3)))-0.0021*x(4))/0.0105];
    sys = neurNetContrSys(nonlinearSys(f), neuralNetwork.readONNXNetwork('model-cartPole.onnx'), 0.02);
    goalSet = interval(-[0.001; inf; 0.001; 0.001], [0.001; inf; 0.001; 0.001]);
    spec = specification(goalSet, 'safeSet', interval(8, params.tFinal));
    [res, R] = verify(sys, spec, params, options, true, 10);
end

function [R, res] = aux_docking()
    % example_neuralNet_reach_10_spacecraftDocking.m: the reach and the script's check
    m = 12;
    n = 0.001027;
    params.tFinal = 40;
    params.R0 = polyZonotope(interval([70; 70; -0.28; -0.28], [106; 106; 0.28; 0.28]));
    options.timeStep = 0.1;
    options.alg = 'lin';
    options.tensorOrder = 2;
    options.taylorTerms = 4;
    options.zonotopeOrder = 20;
    options.nn = struct();
    options.nn.poly_method = "regression";
    A = [0 0 1 0; 0 0 0 1; 3*n^2 0 0 2*n; 0 0 -2*n 0];
    B = [0 0; 0 0; 1/m 0; 0 1/m];
    f = @(x, u) A*x(1:4,:) + B*u(1:2,:);
    sys = neurNetContrSys(nonlinearSys(f), ...
        neuralNetwork.readONNXNetwork('controller_spacecraftDocking.onnx'), 0.1);
    R = reach(sys, params, options);
    % the script's check
    if aux_check_reach_set(R, n)
        res = 'VERIFIED';
    else
        res = 'UNKNOWN';
    end
end

function [R, res] = aux_double_pendulum(past)
    % example_neuralNet_reach_05_doublePendulum_lessRobust.m; past: the reach goes on after the
    % first violation, up to t = 0.2 (to show the growth of the sets), instead of verify
    params.tFinal = 1;
    if past
        params.tFinal = 0.2;
    end
    params.R0 = zonotope(interval([1; 1; 1; 1], [1.3; 1.3; 1.3; 1.3]));
    options.timeStep = 0.01;
    options.alg = 'lin';
    options.tensorOrder = 2;
    options.taylorTerms = 4;
    options.zonotopeOrder = 20;
    options.nn = struct();
    options.nn.poly_method = "singh";
    sys = neurNetContrSys(nonlinearSys(@doublePendulum), ...
        neuralNetwork.readONNXNetwork('controller_double_pendulum_less_robust.onnx'), 0.05);
    spec = specification(interval([-1.7; -1.7; -1.7; -1.7], [2; 2; 2; 2]), 'safeSet');
    if past
        R = reach(sys, params, options);
        res = 'REACH';
    else
        [res, R] = verify(sys, spec, params, options, true);
    end
end

function aux_write(file, R, res, docking)
    % the interval of every set over a step (Docking: and the bound of |v| - 2n |s| as
    % CORACPP_BENCHMARK_SETS writes it, 'extra,0,t0,t1,bound'), then the verdict
    fid = fopen(file, 'w');
    for i = 1:numel(R)
        for k = 1:numel(R(i).timeInterval.set)
            I = interval(R(i).timeInterval.set{k});
            t = R(i).timeInterval.time{k};
            fprintf(fid, 'set,0,%.17g,%.17g', infimum(t), supremum(t));
            fprintf(fid, ',%.17g', infimum(I));
            fprintf(fid, ',%.17g', supremum(I));
            fprintf(fid, '\n');
            if docking
                fprintf(fid, 'extra,0,%.17g,%.17g,%.17g\n', infimum(t), supremum(t), ...
                    aux_speed_excess(zonotope(R(i).timeInterval.set{k}), 0.001027));
            end
        end
    end
    fprintf(fid, 'result,%s\n', res);
    fclose(fid);
end

function bound = aux_speed_excess(Z, n)
    % an upper bound of |v| - 2n |s| on Z: |v| <= max_k u_k'v / cos(pi/32) over 32 directions u_k,
    % |s| >= d's for a unit d (the direction of the center's s, and (1,1)/sqrt(2)); the smaller bound
    % of the two, each the largest support of Z in the directions (-2n d, u_k / cos(pi/32))
    c = center(Z);
    G = generators(Z);
    f = 1 / cos(pi/32);
    bound = inf;
    for d = [c(1:2) / norm(c(1:2)), [1; 1] / sqrt(2)]
        b = -inf;
        for k = 0:31
            a = [-2*n*d; f*cos(2*pi*k/32); f*sin(2*pi*k/32)];
            b = max(b, a' * c + sum(abs(a' * G)));
        end
        bound = min(bound, b);
    end
end

function isVeri = aux_check_reach_set(R,n)
    % aux_checkReachSet of example_neuralNet_reach_10_spacecraftDocking.m, unchanged
    % check specification in reachable set

    % iterate through all timeInterval solutions
    for i=1:numel(R)
        R_i = R(i);
        for j=1:numel(R_i.timeInterval.set)
            % get current reachable set
            R_ij = polyZonotope(R_i.timeInterval.set{j});
            time_ij = R_i.timeInterval.time{j};

            % apply order reduction and restructure GI
            R_ij = reduce(R_ij,'girard',4);
            R_ij = polyZonotope( ...
                R_ij.c, ...
                [R_ij.G R_ij.GI], ...
                [],blkdiag(R_ij.E,eye(size(R_ij.GI,2))));

            % compute x^2
            Q = cell(1,4);
            for q = 1:4
                Q_i = zeros(4, 4);
                Q_i(q, q) = 1;
                Q{q} = Q_i;
            end
            R_ij = quadMap(R_ij, Q);

            % sum respective terms
            R_ij = [1 1 0 0; 0 0 1 1] * R_ij;

            % compute 2*n before computing root to reduce domain
            R_ij = [(2*n)^2 0;0 1] * R_ij;

            % apply order reduction
            % R_ij = reduce(R_ij,'girard',4);
        
            % compute square root
            nn_sqrt = neuralNetwork({ ...
                nnRootLayer()} ...
            );
            R_ij_int = interval(R_ij);
            nn_sqrt.layers{1}.l = max(R_ij_int.inf, [0;0]);
            nn_sqrt.layers{1}.u = R_ij_int.sup;
            nn_sqrt.layers{1}.order = 1;
            optionsSqrt = struct;
            optionsSqrt.nn.remove_GI = false;
            optionsSqrt.nn.reuse_bounds = true;
            optionsSqrt.nn.num_generators = 10000;
            optionsSqrt.nn.poly_method = 'singh';
            R_ij = nn_sqrt.evaluate(R_ij,optionsSqrt);
        
            % finish each side of inequality
            R_ij = R_ij + [0.2;0];

            % determine safety
            R_ij = [1,-1] * R_ij;
            R_ij_int = interval(R_ij);
            isVeri = 0 <= R_ij_int.inf;
            if ~isVeri
                % try again with splitting
                R_ij_int = interval(R_ij, 'split');
                isVeri = 0 <= R_ij_int.inf;
            end

            if ~isVeri
                fprintf('Unable to verify t \\in [%.2f,%.2f].\n',time_ij.inf,time_ij.sup);
                return
            end
        end
    end

    % no violation found
    isVeri = true;   
end

% ------------------------------ END OF CODE ------------------------------
