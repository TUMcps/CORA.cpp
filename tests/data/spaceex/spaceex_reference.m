% spaceex_reference - what CORA builds from the SpaceEx models of the tests, as JSON files
%
% The matrices, sets, resets and names of the converted systems; functions as their values at the
% three points of aux_point. Written with CORA in MATLAB R2024b; test_spaceex_spaceex2cora_models reads them.
%
% Syntax:
%    spaceex_reference(xmlFiles, refDir, workDir)
%
% Inputs:
%    xmlFiles - cell array of paths of xml files
%    refDir - folder for <model>_parallel.json and <model>_flat.json
%    workDir - folder on the MATLAB path for the files that CORA generates

function spaceex_reference(xmlFiles, refDir, workDir)
for f = 1:numel(xmlFiles)
    [~,base] = fileparts(xmlFiles{f});
    for parallel = [true false]
        mode = 'flat'; if parallel, mode = 'parallel'; end
        name = sprintf('sx%d_%d',f,parallel); % short: MATLAB cuts function names after 63 characters
        out = struct('model',base,'mode',mode);
        try
            dir_ = fullfile(workDir,name);
            evalc('spaceex2cora(xmlFiles{f},parallel,[],name,dir_);');
            [~,data] = evalc('SX2structHA(xmlFiles{f},parallel,[],name);');
            evalc('sys = feval(name);');
            out.system = aux_system(sys);
            for i = 1:numel(data.components)
                c = data.components{i};
                loc = {c.outputsLocal.name}; glo = {c.outputsGlobal.name};
                if ~parallel, loc = {}; end % the output matrix of a flat automaton has the global outputs only
                out.names{i} = struct('name',char(c.name),'states',{aux_names(c.states)},'inputs',{aux_names(c.inputs)}, ...
                    'outputs',{[cellfun(@char,loc,'UniformOutput',false) cellfun(@char,glo,'UniformOutput',false)]});
            end
        catch ME
            out.error = ME.message;
        end
        fid = fopen(fullfile(refDir,[base '_' mode '.json']),'w');
        fprintf(fid,'%s\n',jsonencode(out,'ConvertInfAndNaN',false)); fclose(fid);
        if isfield(out,'error'), fprintf('%s %s: ERROR %s\n',base,mode,strrep(out.error,newline,' '));
        else, fprintf('%s %s: %s\n',base,mode,out.system.class); end
    end
end
end

function n = aux_names(s)
n = arrayfun(@(v) char(v.name),s,'UniformOutput',false);
end

function s = aux_system(sys)
s.class = class(sys);
if isa(sys,'hybridAutomaton')
    s.locations = arrayfun(@aux_location,reshape(sys.location,1,[]),'UniformOutput',false);
elseif isa(sys,'parallelHybridAutomaton')
    s.components = arrayfun(@aux_system,reshape(sys.components,1,[]),'UniformOutput',false);
    s.binds = cellfun(@aux_matrix,sys.bindsInputs,'UniformOutput',false);
else
    s = aux_flow(sys);
end
end

function s = aux_flow(sys)
s.class = class(sys);
if isa(sys,'linearSys')
    s.A = aux_matrix(sys.A); s.B = aux_matrix(sys.B); s.c = aux_matrix(sys.c);
    s.C = aux_matrix(sys.C); s.D = aux_matrix(sys.D); s.k = aux_matrix(sys.k);
else
    s.f = aux_samples(sys.mFile,sys.nrOfDims,sys.nrOfInputs);
    if ~isempty(sys.out_mFile), s.g = aux_samples(sys.out_mFile,sys.nrOfDims,sys.nrOfInputs); end
end
end

function s = aux_location(loc)
s = struct('name',loc.name,'invariant',aux_set(loc.invariant),'flow',aux_flow(loc.contDynamics));
s.transitions = {};
for t = reshape(loc.transition,1,[])
    if isemptyobject(t), continue; end
    r = t.reset;
    if isa(r,'linearReset')
        reset = struct('A',aux_matrix(r.A),'B',aux_matrix(r.B),'c',aux_matrix(r.c));
    else
        reset = struct('f',{aux_samples(r.f,r.preStateDim,r.inputDim)});
    end
    label = ''; if ~isempty(t.syncLabel), label = char(t.syncLabel); end
    s.transitions{end+1} = struct('target',t.target,'label',label,'guard',aux_set(t.guard),'reset',reset);
end
end

function s = aux_set(S)
s = struct('class',class(S),'dim',dim(S));
if isa(S,'polytope')
    constraints(S);
    s.A = aux_matrix(S.A); s.b = aux_matrix(S.b); s.Ae = aux_matrix(S.Ae); s.be = aux_matrix(S.be);
elseif isa(S,'levelSet')
    op = S.compOp; if ~iscell(op), op = {op}; end
    s.ops = op; s.values = aux_samples(@(x,u) S.funHan(x),dim(S),0);
end
end

function s = aux_samples(f,n,m)
s = cell(1,3);
for k = 1:3
    [x,u] = aux_point(k,n,m);
    y = f(x,u);
    s{k} = aux_matrix(double(y));
end
end

function [x,u] = aux_point(k,n,m)
x = 0.5 + 0.1*mod((1:n)'*k,7); u = 0.7 + 0.1*mod((1:m)'*k,5);
end

function s = aux_matrix(M)
M = full(double(M));
s = struct('rows',size(M,1),'cols',size(M,2),'data',{num2cell(reshape(M.',1,[]))});
end
