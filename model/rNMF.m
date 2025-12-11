function [W, H, obj] = rNMF(X, k, options)

% 参数设置
if nargin < 3
    options = struct();
end

if ~isfield(options, 'maxIter'), options.maxIter = 100; end
if ~isfield(options, 'tol'), options.tol = 1e-4; end
if ~isfield(options, 'verbose'), options.verbose = false; end

% 获取数据维度
[n_features, n_samples] = size(X);

% 确保数据非负
if any(X(:) < 0)
    warning('rNMF: 数据包含负值，已自动调整为非负');
    X = X - min(X(:));
end

% 初始化 W 和 H
rng(42);
W = abs(randn(n_features, k)) * 0.5 + 0.5;
H = abs(randn(k, n_samples)) * 0.5 + 0.5;

% 确保初始化非零
W = max(W, eps);
H = max(H, eps);

% 初始化权重矩阵 D (对角矩阵)
D = eye(n_samples);

% 记录目标函数
obj = zeros(options.maxIter, 1);

% 主迭代循环
for iter = 1:options.maxIter
    % 更新 W
    numerator = X * D * H';
    denominator = W * H * D * H' + eps;
    W = W .* (numerator ./ denominator);
    
    % 确保W非负且非零
    W = max(W, eps);
    
    % 处理可能的NaN或Inf
    W(isnan(W)) = eps;
    W(isinf(W)) = 1;
    
    % 归一化 W
    col_norms = sqrt(sum(W.^2, 1));
    col_norms(col_norms == 0) = 1;
    W = bsxfun(@rdivide, W, col_norms);
    
    % 更新 H
    numerator = W' * X * D;
    denominator = (W' * W) * H * D + eps;
    H = H .* (numerator ./ denominator);
    
    % 确保H非负且非零
    H = max(H, eps);
    
    % 处理可能的NaN或Inf
    H(isnan(H)) = eps;
    H(isinf(H)) = 1;
    
    % 更新权重矩阵 D (基于L2,1范数)
    E = X - W * H;
    % 计算每列的L2范数
    col_norms = sqrt(sum(E.^2, 1));
    % 更新权重 (L2,1范数的权重)
    d_diag = 1 ./ (2 * col_norms + eps);
    d_diag(isinf(d_diag)) = 1;
    d_diag(isnan(d_diag)) = 1;
    D = diag(d_diag);
    
    % 计算目标函数 (L2,1范数)
    obj(iter) = sum(sqrt(sum((X - W * H).^2, 1)));
    
    % 检查目标函数是否有效
    if isnan(obj(iter)) || isinf(obj(iter))
        warning('rNMF: 目标函数为NaN或Inf，停止迭代');
        obj = obj(1:iter);
        break;
    end
    
    % 显示进度
    if options.verbose && (mod(iter, 10) == 0 || iter == 1)
        fprintf('rNMF - Iter %d: obj = %.6f\n', iter, obj(iter));
    end
    
    % 检查收敛
    if iter > 1 && abs(obj(iter) - obj(iter-1)) / (abs(obj(iter-1)) + eps) < options.tol
        if options.verbose
            fprintf('rNMF converged at iteration %d\n', iter);
        end
        obj = obj(1:iter);
        break;
    end
end

if iter == options.maxIter && options.verbose
    fprintf('rNMF reached maximum iterations\n');
end

% 最终检查
if any(isnan(W(:))) || any(isnan(H(:)))
    warning('rNMF: 输出包含NaN，使用随机初始化');
    W = abs(randn(n_features, k)) * 0.5 + 0.5;
    H = abs(randn(k, n_samples)) * 0.5 + 0.5;
end

end