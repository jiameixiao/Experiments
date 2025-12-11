function [Vr, U, V, obj] = ECNMF(X, k, options)

% 参数设置
if nargin < 3
    options = struct();
end

if ~isfield(options, 'maxIter'), options.maxIter = 100; end
if ~isfield(options, 'tol'), options.tol = 1e-5; end
if ~isfield(options, 'lambda'), options.lambda = 0.5; end
if ~isfield(options, 'alpha'), options.alpha = 0.01; end  % 正则化参数
if ~isfield(options, 'verbose'), options.verbose = false; end

% 获取基本信息
n_views = length(X);
n_samples = size(X{1}, 2);
n_features = zeros(1, n_views);

% 预处理数据
for v = 1:n_views
    n_features(v) = size(X{v}, 1);
    if any(X{v}(:) < 0)
        X{v} = X{v} - min(X{v}(:));
    end
    X{v} = double(X{v});
    X{v} = max(X{v}, eps);
end

lambda = options.lambda;
alpha = options.alpha;

% 使用K-means初始化H
rng(42);

% 首先合并所有视图的数据进行k-means
X_combined = [];
for v = 1:n_views
    % 归一化每个视图
    X_norm = X{v} ./ (sqrt(sum(X{v}.^2, 1)) + eps);
    X_combined = [X_combined; X_norm];
end

% 使用k-means初始化
try
    [idx, centroids] = kmeans(X_combined', k, 'MaxIter', 50, 'Replicates', 3);
    
    % 基于k-means结果初始化V
    V_init = zeros(k, n_samples);
    for i = 1:n_samples
        V_init(idx(i), i) = 1;
    end
    % 添加小的随机扰动
    V_init = V_init + abs(randn(k, n_samples)) * 0.1;
    V_init = max(V_init, eps);
catch
    % 如果k-means失败，使用随机初始化
    V_init = abs(randn(k, n_samples)) * 0.5 + 0.5;
end

% 初始化U和V
U = cell(1, n_views);
V = cell(1, n_views);

for v = 1:n_views
    % U的初始化：基于X和V_init
    U{v} = abs(randn(n_features(v), k)) * 0.5 + 0.5;
    U{v} = max(U{v}, eps);
    
    % 归一化U
    col_norms = sqrt(sum(U{v}.^2, 1));
    col_norms(col_norms == 0) = 1;
    U{v} = bsxfun(@rdivide, U{v}, col_norms);
    
    % V使用共同的初始化
    V{v} = V_init;
end

% 初始化共识表示
V_consensus = V_init;

% 记录目标函数
obj = zeros(options.maxIter, 1);

% 自适应lambda策略：逐渐增强一致性
lambda_schedule = linspace(lambda * 0.1, lambda, min(20, options.maxIter));

% 主迭代循环
for iter = 1:options.maxIter
    % 使用自适应lambda（前期弱，后期强）
    if iter <= length(lambda_schedule)
        current_lambda = lambda_schedule(iter);
    else
        current_lambda = lambda;
    end
    
    %% 更新每个视图的 U
    for v = 1:n_views
        % 标准NMF更新 + L2正则化
        numerator = X{v} * V{v}';
        denominator = U{v} * (V{v} * V{v}') + alpha * U{v} + eps;
        U{v} = U{v} .* (numerator ./ denominator);
        
        % 数值稳定性
        U{v} = max(U{v}, eps);
        U{v}(isnan(U{v})) = eps;
        U{v}(isinf(U{v})) = 1;
        
        % 归一化
        col_norms = sqrt(sum(U{v}.^2, 1));
        col_norms(col_norms == 0) = 1;
        U{v} = bsxfun(@rdivide, U{v}, col_norms);
    end
    
    %% 更新每个视图的 V (带一致性约束和正则化)
    for v = 1:n_views
        numerator = U{v}' * X{v} + current_lambda * V_consensus;
        denominator = U{v}' * U{v} * V{v} + current_lambda * V{v} + alpha * V{v} + eps;
        V{v} = V{v} .* (numerator ./ denominator);
        
        % 数值稳定性
        V{v} = max(V{v}, eps);
        V{v}(isnan(V{v})) = eps;
        V{v}(isinf(V{v})) = 1;
        
        % 列归一化（增强判别性）
        col_sums = sum(V{v}, 1);
        col_sums(col_sums == 0) = 1;
        V{v} = bsxfun(@rdivide, V{v}, col_sums);
    end
    
    %% 更新共识表示
    V_consensus_new = zeros(k, n_samples);
    weights = zeros(n_views, 1);
    
    % 计算每个视图的权重（基于重构质量和一致性）
    for v = 1:n_views
        % 重构误差
        recon_error = norm(X{v} - U{v} * V{v}, 'fro');
        
        % 与当前共识的一致性
        consistency = norm(V{v} - V_consensus, 'fro');
        
        % 综合权重（重构好且一致性高的权重大）
        weights(v) = 1 / (recon_error + 0.1 * consistency + eps);
    end
    
    % 归一化权重
    weights = weights / (sum(weights) + eps);
    
    % 加权平均
    for v = 1:n_views
        V_consensus_new = V_consensus_new + weights(v) * V{v};
    end
    
    V_consensus = max(V_consensus_new, eps);
    
    % 列归一化共识表示
    col_sums = sum(V_consensus, 1);
    col_sums(col_sums == 0) = 1;
    V_consensus = bsxfun(@rdivide, V_consensus, col_sums);
    
    %% 计算目标函数
    obj(iter) = 0;
    
    % 重构误差
    for v = 1:n_views
        obj(iter) = obj(iter) + norm(X{v} - U{v} * V{v}, 'fro')^2;
    end
    
    % 一致性项
    for v = 1:n_views
        obj(iter) = obj(iter) + current_lambda * norm(V{v} - V_consensus, 'fro')^2;
    end
    
    % 正则化项
    for v = 1:n_views
        obj(iter) = obj(iter) + alpha * (norm(U{v}, 'fro')^2 + norm(V{v}, 'fro')^2);
    end
    
    % 检查目标函数有效性
    if isnan(obj(iter)) || isinf(obj(iter))
        warning('ECNMF: 目标函数为NaN或Inf');
        obj = obj(1:iter);
        break;
    end
    
    % 显示进度
    if options.verbose && (mod(iter, 10) == 0 || iter == 1)
        fprintf('ECNMF - Iter %d: obj = %.6f, lambda = %.3f\n', iter, obj(iter), current_lambda);
    end
    
    % 检查收敛
    if iter > 1 && abs(obj(iter) - obj(iter-1)) / (abs(obj(iter-1)) + eps) < options.tol
        if options.verbose
            fprintf('ECNMF converged at iteration %d\n', iter);
        end
        obj = obj(1:iter);
        break;
    end
end

% 输出：使用增强的共识表示
Vr = V_consensus;

% 最后再做一次归一化，增强判别性
col_sums = sum(Vr, 1);
col_sums(col_sums == 0) = 1;
Vr = bsxfun(@rdivide, Vr, col_sums);

% 确保输出有效
Vr = max(Vr, eps);
Vr(isnan(Vr)) = eps;
Vr(isinf(Vr)) = 1;

if iter == options.maxIter && options.verbose
    fprintf('ECNMF reached maximum iterations\n');
end

end