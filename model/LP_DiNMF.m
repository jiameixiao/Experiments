function [H, W, obj] = LP_DiNMF(X, k, options)

% 参数设置
if nargin < 3
    options = struct();
end

if ~isfield(options, 'maxIter'), options.maxIter = 100; end
if ~isfield(options, 'tol'), options.tol = 1e-5; end
if ~isfield(options, 'lambda'), options.lambda = 0.01; end  % 降低默认值
if ~isfield(options, 'k_nn'), options.k_nn = 5; end
if ~isfield(options, 'verbose'), options.verbose = false; end

% 获取基本信息
n_views = length(X);
n_samples = size(X{1}, 2);
lambda = options.lambda;

% 预处理数据
for v = 1:n_views
    if any(X{v}(:) < 0)
        X{v} = X{v} - min(X{v}(:));
    end
    X{v} = double(X{v});
    X{v} = max(X{v}, eps);
end

% 初始化基矩阵和表示矩阵
rng(42);
W = cell(1, n_views);
H_all = cell(1, n_views);

for v = 1:n_views
    d = size(X{v}, 1);
    % 简化为单层
    W{v} = abs(randn(d, k)) * 0.5 + 0.5;
    W{v} = max(W{v}, eps);
    
    col_norms = sqrt(sum(W{v}.^2, 1));
    col_norms(col_norms == 0) = 1;
    W{v} = bsxfun(@rdivide, W{v}, col_norms);
    
    % 初始化表示矩阵
    H_all{v} = abs(randn(k, n_samples)) * 0.5 + 0.5;
    H_all{v} = max(H_all{v}, eps);
end

% 构建图拉普拉斯矩阵
L = cell(1, n_views);
for v = 1:n_views
    try
        % 构建k近邻图
        S = construct_knn_graph(X{v}', min(options.k_nn, n_samples-1));
        D = diag(sum(S, 2));
        L{v} = D - S;
        % 归一化拉普拉斯
        D_sqrt_inv = diag(1 ./ (sqrt(diag(D)) + eps));
        L{v} = D_sqrt_inv * L{v} * D_sqrt_inv;
    catch
        % 如果图构建失败，使用单位矩阵
        L{v} = eye(n_samples);
    end
end

% 记录目标函数
obj = zeros(options.maxIter, 1);

% 主迭代循环
for iter = 1:options.maxIter
    for v = 1:n_views
        % 更新 W
        numerator = X{v} * H_all{v}';
        denominator = W{v} * (H_all{v} * H_all{v}') + eps;
        W{v} = W{v} .* (numerator ./ denominator);
        
        % 数值稳定性处理
        W{v} = max(W{v}, eps);
        W{v}(isnan(W{v})) = eps;
        W{v}(isinf(W{v})) = 1;
        
        % 归一化
        col_norms = sqrt(sum(W{v}.^2, 1));
        col_norms(col_norms == 0) = 1;
        W{v} = bsxfun(@rdivide, W{v}, col_norms);
        
        % 更新 H (带图正则化)
        numerator = W{v}' * X{v};
        denominator = W{v}' * W{v} * H_all{v} + lambda * H_all{v} * L{v} + eps;
        H_all{v} = H_all{v} .* (numerator ./ denominator);
        
        % 数值稳定性处理
        H_all{v} = max(H_all{v}, eps);
        H_all{v}(isnan(H_all{v})) = eps;
        H_all{v}(isinf(H_all{v})) = 1;
    end
    
    % 计算目标函数值
    obj(iter) = 0;
    for v = 1:n_views
        % 重构误差
        obj(iter) = obj(iter) + norm(X{v} - W{v} * H_all{v}, 'fro')^2;
        
        % 图正则化项
        try
            obj(iter) = obj(iter) + lambda * trace(H_all{v} * L{v} * H_all{v}');
        catch
            % 如果trace计算失败，忽略这一项
        end
    end
    
    % 检查目标函数有效性
    if isnan(obj(iter)) || isinf(obj(iter))
        warning('LP-DiNMF: 目标函数为NaN或Inf');
        obj = obj(1:iter);
        break;
    end
    
    % 显示进度
    if options.verbose && (mod(iter, 10) == 0 || iter == 1)
        fprintf('LP-DiNMF - Iter %d: obj = %.6f\n', iter, obj(iter));
    end
    
    % 检查收敛
    if iter > 1 && abs(obj(iter) - obj(iter-1)) / (abs(obj(iter-1)) + eps) < options.tol
        if options.verbose
            fprintf('LP-DiNMF converged at iteration %d\n', iter);
        end
        obj = obj(1:iter);
        break;
    end
end

% 融合所有视图的表示
H = zeros(k, n_samples);
for v = 1:n_views
    H = H + H_all{v};
end
H = H / n_views;

if iter == options.maxIter && options.verbose
    fprintf('LP-DiNMF reached maximum iterations\n');
end

end

%% 辅助函数：构建k近邻图
function S = construct_knn_graph(data, k)
    % data: [样本数 × 特征数]
    % k: 近邻数量
    % S: [样本数 × 样本数] 相似度矩阵
    
    n = size(data, 1);
    S = zeros(n, n);
    
    % 计算距离矩阵
    D = pdist2(data, data, 'euclidean');
    
    % 对每个样本找k近邻
    for i = 1:n
        [sorted_dist, idx] = sort(D(i, :));
        neighbors = idx(2:min(k+1, length(idx)));  % 排除自己
        
        % 使用热核，防止除零
        sigma = mean(sorted_dist(2:min(k+1, length(idx)))) + eps;
        S(i, neighbors) = exp(-D(i, neighbors).^2 / (2 * sigma^2));
    end
    
    % 对称化
    S = max(S, S');
    
    % 确保对角线为0
    S = S - diag(diag(S));
end