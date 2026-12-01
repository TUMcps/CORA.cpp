% rl_reference - a few steps of CORA's agentDDPG and agentTD3 from fixed weights and transitions
% (the body of trainNetworkStep, which is protected, written with the public methods of actor and critic)
function rl_reference()
fid = 1;
scenarios = {
  'ddpg_point_point',  'ddpg', 'point', 'point', false, 0.5;
  'ddpg_set_point',    'ddpg', 'set',   'point', false, 0.5;
  'ddpg_set_set_held', 'ddpg', 'set',   'set',   false, 0.5;
  'ddpg_set_set_exact','ddpg', 'set',   'set',   true,  0.5;
  'td3_point_point',   'td3',  'point', 'point', false, 0.5;
  'td3_set_set_held',  'td3',  'set',   'set',   false, 0.0;
  };
for s = 1:size(scenarios,1)
    aux_run(fid, scenarios{s,:});
end
end

function nn = aux_network(sizes, acts, offset)
layers = {};
for k = 1:numel(sizes)-1
    out = sizes(k+1); in = sizes(k);
    W = zeros(out,in); b = zeros(out,1);
    for i = 1:out
        for j = 1:in
            W(i,j) = 0.8*sin(1.3*i + 0.7*j + k + offset);
        end
        b(i) = 0.1*cos(i + k + offset);
    end
    layers{end+1} = nnLinearLayer(W,b); %#ok<AGROW>
    if strcmp(acts{k},'relu'), layers{end+1} = nnReLULayer(); end %#ok<AGROW>
    if strcmp(acts{k},'tanh'), layers{end+1} = nnTanhLayer(); end %#ok<AGROW>
end
nn = neuralNetwork(layers);
end

function aux_run(fid, name, kind, actorMethod, criticMethod, exact, omega)
B = 6; n = 2; m = 1;
options.rl.gamma = .9; options.rl.tau = .05; options.rl.batchsize = B; options.rl.buffersize = 100;
options.rl.noise = .1; options.rl.expNoiseTarget = 0;
options.rl.actor.nn.use_approx_error = true; options.rl.actor.nn.poly_method = 'bounds';
options.rl.actor.nn.train.optim = nnAdamOptimizer(1e-2,.9,.999,1e-8,0);
options.rl.actor.nn.train.method = actorMethod; options.rl.actor.nn.train.eta = .1; options.rl.actor.nn.train.omega = omega;
options.rl.actor.nn.train.exact_backprop = exact;
options.rl.critic.nn.use_approx_error = true; options.rl.critic.nn.poly_method = 'bounds';
options.rl.critic.nn.train.optim = nnAdamOptimizer(1e-2,.9,.999,1e-8,1e-2);
options.rl.critic.nn.train.method = criticMethod; options.rl.critic.nn.train.eta = .01;
options.rl.critic.nn.train.exact_backprop = exact;
nnActor = aux_network([n 8 m], {'relu','tanh'}, 0);
nnCritic = aux_network([n+m 8 1], {'relu','identity'}, 1);
if strcmp(kind,'ddpg')
    agent = agentDDPG(nnActor,nnCritic,options);
else
    nnCritic2 = aux_network([n+m 8 1], {'relu','identity'}, 2);
    agent = agentTD3(nnActor,nnCritic,nnCritic2,options);
end
opts = agent.options;
noiseBatchG = repmat(eye(opts.rl.actor.nn.train.num_init_gens)*opts.rl.noise,1,1,B);
steps = 3;
fprintf(fid,'SCENARIO %s\n',name);
for t = 1:steps
    % the batch of the step
    S = zeros(n,B); A = zeros(m,B); R = zeros(1,B); S2 = zeros(n,B); D = zeros(1,B);
    for i = 1:B
        for j = 1:n
            S(j,i)  = mod(0.37*(i+B*(t-1)) + 0.21*j, 1);
            S2(j,i) = mod(0.61*(i+B*(t-1)) + 0.33*j + 0.2, 1);
        end
        A(1,i) = sin(1.7*(i+B*(t-1)));
        R(i)   = -abs(S2(1,i)) - 0.01*abs(S2(2,i));
        D(i)   = double(mod(i+t,5) == 0);
    end
    batch = cell(1,5);
    batch{1} = single(S); batch{3} = single(R); batch{4} = single(S2); batch{5} = single(D);
    if strcmp(criticMethod,'set')
        [c,G] = agent.actor.nn.evaluateZonotopeBatch_(single(S),single(noiseBatchG),opts.rl.actor,agent.actor.idxLayer);
        q = size(G,2); qc = opts.rl.critic.nn.train.num_init_gens;
        Z = zeros(m,1+qc,B,'single'); Z(:,1,:) = c; Z(:,2:1+q,:) = G;
        batch{2} = Z;
    else
        batch{2} = single(A);
    end
    % trainNetworkStep
    nextTargetAction = agent.targetActor.nn.evaluate_(batch{4},opts.rl.actor,agent.targetActor.idxLayer);
    targetQ = agent.targetCritic.nn.evaluate_([batch{4};nextTargetAction],opts.rl.critic,agent.targetCritic.idxLayer);
    if strcmp(kind,'td3')
        targetQ2 = agent.targetCritic2.nn.evaluate_([batch{4};nextTargetAction],opts.rl.critic,agent.targetCritic2.idxLayer);
        targetQ = min(targetQ,targetQ2);
    end
    targetBatch = batch{3} + (~batch{5}).*opts.rl.gamma.*targetQ;
    [agent.critic,cl] = agent.critic.train(batch,targetBatch,opts,noiseBatchG);
    cl1 = cl;
    if strcmp(kind,'td3')
        [agent.critic2,cl2] = agent.critic2.train(batch,targetBatch,opts,noiseBatchG);
        cl.center = (cl1.center+cl2.center)/2; cl.vol = (cl1.vol+cl2.vol)/2;
    end
    [agent.actor,al] = agent.actor.train(agent.critic,batch,opts,noiseBatchG);
    agent.targetCritic = agent.targetCritic.updateTargetCritic(agent.critic,opts);
    if strcmp(kind,'td3')
        agent.targetCritic2 = agent.targetCritic2.updateTargetCritic(agent.critic2,opts);
    end
    agent.targetActor = agent.targetActor.updateTargetActor(agent.actor,opts);
    fprintf(fid,'STEP %d critic_center %.9g critic_vol %.9g actor_center %.9g actor_vol %.9g\n',t,cl.center,cl.vol,al.center,al.vol);
end
aux_print(fid,'actor',agent.actor.nn); aux_print(fid,'critic',agent.critic.nn);
aux_print(fid,'target_actor',agent.targetActor.nn); aux_print(fid,'target_critic',agent.targetCritic.nn);
if strcmp(kind,'td3'), aux_print(fid,'critic2',agent.critic2.nn); aux_print(fid,'target_critic2',agent.targetCritic2.nn); end
end

function aux_print(fid,label,nn)
fprintf(fid,'NET %s',label);
for k = 1:numel(nn.layers)
    L = nn.layers{k};
    if isa(L,'nnLinearLayer')
        W = gather(double(L.W)); b = gather(double(L.b));
        fprintf(fid,' W'); fprintf(fid,' %.9g',W.'); fprintf(fid,' b'); fprintf(fid,' %.9g',b);
    end
end
fprintf(fid,'\n');
end
