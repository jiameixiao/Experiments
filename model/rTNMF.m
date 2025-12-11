function [S, U, V, obj] = rTNMF(X, k, options)

% 参数设置
if nargin < 3
    options = struct();
end

if ~isfield(options, 'maxIter'), options.maxIter = 100; end
if ~isfield(options, 'tol'), options.tol = 1e-5; end
if ~isfield(options, 'lambda'), options.lambda = 0.01; end  % 降低默认lambda值
if ~isfield(options, 'verbose'), options.verbose = false; end

% 获取基本信息
n_views = length(X);
n_samples = size(X{1}, 2);
n_features = zeros(1, n_views);

% 预处理：确保所有视图数据非负
for v = 1:n_views
    n_features(v) = size(X{v}, 1);
    if any(X{v}(:) < 0)
        X{v} = X{v} - min(X{v}(:));
    end
    X{v} = max(X{v}, eps);
end

lambda = options.lambda;

rng(42);
U = cell(1, n_views);
V = cell(1, n_views);
D = cell(1, n_views);

% 先用简单NMF初始化每个视图
for v = 1:n_views
    % 简单的NMF初始化
    U_init = abs(randn(n_features(v), k)) * 0.5 + 0.5;
    H_init = abs(randn(k, n_samples)) * 0.5 + 0.5;
    
    % 运行几次迭代来改进初始化
    for init_iter = 1:10
        U_init = U_init .* ((X{v} * H_init') ./ (U_init * (H_init * H_init') + eps));
        U_init = max(U_init, eps);
        
        H_init = H_init .* ((U_init' * X{v}) ./ ((U_init' * U_init) * H_init + eps));
        H_init = max(H_init, eps);
    end
    
    U{v} = U_init;
    V{v} = H_init';  % V是 [样本×k]
    
    % 归一化U
    col_norms = sqrt(sum(U{v}.^2, 1));
    col_norms(col_norms == 0) = 1;
    U{v} = bsxfun(@rdivide, U{v}, col_norms);
    
    % 初始化权重矩阵为单位矩阵
    D{v} = eye(n_samples);
end

V_mean = zeros(n_samples, k);
for v = 1:n_views
    V_mean = V_mean + V{v} / n_views;
end
% S初始化为单位矩阵附近的值，保持对称性
S = eye(k) * 0.8 + abs(randn(k, k)) * 0.2;
S = max(S, eps);

% 记录目标函数
obj = zeros(options.maxIter, 1);

% 主迭代循环
for iter = 1:options.maxIter
    % ========== 更新每个视图的 U^v ==========
    for v = 1:n_views
        % U^v ← U^v .* (X^v * D^v * V^v * S^T) ./ (U^v * S * V^v^T * D^v * V^v * S^T)
        numerator = X{v} * D{v} * V{v} * S';
        denominator = U{v} * (S * (V{v}' * D{v} * V{v}) * S') + eps;
        
        U{v} = U{v} .* sqrt(numerator ./ denominator);  % 使用平方根更新，更稳定
        
        % 数值稳定性处理
        U{v} = max(U{v}, eps);
        U{v}(isnan(U{v})) = eps;
        U{v}(isinf(U{v})) = 1;
        
        % 归一化 - 对每一列归一化
        col_norms = sqrt(sum(U{v}.^2, 1));
        col_norms(col_norms == 0) = 1;
        U{v} = bsxfun(@rdivide, U{v}, col_norms);
    end
    
    % ========== 更新共享矩阵 S ==========
    S_numerator = zeros(k, k);
    S_denominator = zeros(k, k);
    
    for v = 1:n_views
        % S ← S .* (Σ_v U^v^T * X^v * D^v * V^v) ./ (Σ_v U^v^T * U^v * S * V^v^T * D^v * V^v + λ*S)
        S_numerator = S_numerator + U{v}' * X{v} * D{v} * V{v};
        S_denominator = S_denominator + (U{v}' * U{v}) * S * (V{v}' * D{v} * V{v});
    end
    S_denominator = S_denominator + lambda * S + eps;
    
    S = S .* sqrt(S_numerator ./ S_denominator);  % 平方根更新
    
    % 数值稳定性处理
    S = max(S, eps);
    S(isnan(S)) = eps;
    S(isinf(S)) = 1;
    
    % 对S进行对称化处理，保持其结构
    S = (S + S') / 2;
    
    % ========== 更新每个视图的 V^v ==========
    for v = 1:n_views
        % V^v ← V^v .* (D^v * X^v^T * U^v * S) ./ (D^v * V^v * S^T * U^v^T * U^v * S)
        numerator = D{v} * (X{v}' * U{v} * S);
        denominator = D{v} * (V{v} * (S' * (U{v}' * U{v}) * S)) + eps;
        
        V{v} = V{v} .* sqrt(numerator ./ denominator);  % 平方根更新
        
        % 数值稳定性处理
        V{v} = max(V{v}, eps);
        V{v}(isnan(V{v})) = eps;
        V{v}(isinf(V{v})) = 1;
    end
    
    % ========== 更新权重矩阵 D^v（用于鲁棒性 - L2,1范数）==========

    for v = 1:n_views
        % 计算残差: E^v = X^v - U^v * S * (V^v)^T
        E = X{v} - U{v} * S * V{v}';
        
        % 计算每个样本(列)的L2范数
        sample_norms = sqrt(sum(E.^2, 1))';  % [n × 1]
        
        % 更新权重 (L2,1范数的权重) - 添加平滑项避免权重过小
        smooth_factor = 0.1 * mean(sample_norms);  % 自适应平滑因子
        d_diag = 1 ./ (2 * sample_norms + smooth_factor + eps);
        
        % 限制权重的范围，避免极端值
        d_diag = min(d_diag, 100);  % 上限
        d_diag = max(d_diag, 0.01);  % 下限
        
        d_diag(isinf(d_diag)) = 1;
        d_diag(isnan(d_diag)) = 1;
        
        % 渐进式更新权重，避免突变
        D_new = diag(d_diag);
        if iter > 1
            D{v} = 0.7 * D{v} + 0.3 * D_new;  % 混合旧权重和新权重
        else
            D{v} = D_new;
        end
    end
    
    % ========== 计算目标函数值 ==========
    obj(iter) = 0;
    for v = 1:n_views
        % L2,1范数：每个样本残差的L2范数之和
        E = X{v} - U{v} * S * V{v}';
        obj(iter) = obj(iter) + sum(sqrt(sum(E.^2, 1)));
    end
    % 正则化项
    obj(iter) = obj(iter) + lambda * norm(S, 'fro')^2;
    
    % 检查目标函数是否有效
    if isnan(obj(iter)) || isinf(obj(iter))
        warning('rTNMF: 目标函数为NaN或Inf，停止迭代');
        obj = obj(1:iter);
        break;
    end
    
    % 显示进度
    if options.verbose && (mod(iter, 10) == 0 || iter == 1)
        fprintf('rTNMF - Iter %d: obj = %.6f\n', iter, obj(iter));
    end
    
    % 检查收敛
    if iter > 1 && abs(obj(iter) - obj(iter-1)) / (abs(obj(iter-1)) + eps) < options.tol
        if options.verbose
            fprintf('rTNMF converged at iteration %d\n', iter);
        end
        obj = obj(1:iter);
        break;
    end
end

if iter == options.maxIter && options.verbose
    fprintf('rTNMF reached maximum iterations\n');
end

for v = 1:n_views
    if any(isnan(U{v}(:))) || any(isnan(V{v}(:)))
        warning('rTNMF: 视图%d的输出包含NaN，使用备份初始化', v);
        U{v} = abs(randn(n_features(v), k)) * 0.5 + 0.5;
        V{v} = abs(randn(n_samples, k)) * 0.5 + 0.5;
    end
end

if any(isnan(S(:)))
    warning('rTNMF: S包含NaN，使用单位矩阵初始化');
    S = eye(k);
end

end