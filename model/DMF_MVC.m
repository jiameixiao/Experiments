function [H, U, V, obj] = DMF_MVC(X, k, options)

% 参数设置
if nargin < 3
    options = struct();
end

if ~isfield(options, 'maxIter'), options.maxIter = 100; end
if ~isfield(options, 'tol'), options.tol = 1e-5; end
if ~isfield(options, 'lambda'), options.lambda = 0.1; end
if ~isfield(options, 'verbose'), options.verbose = false; end

% 获取基本信息
n_views = length(X);
n_samples = size(X{1}, 2);
n_features = zeros(1, n_views);

% 预处理数据
for v = 1:n_views
    n_features(v) = size(X{v}, 1);
    % 确保数据非负
    if any(X{v}(:) < 0)
        X{v} = X{v} - min(X{v}(:));
    end
    X{v} = double(X{v});
    X{v} = max(X{v}, eps);
end

lambda = options.lambda;

% 初始化
rng(42);
U = cell(1, n_views);
V = cell(1, n_views);
for v = 1:n_views
    U{v} = abs(randn(n_features(v), k)) * 0.5 + 0.5;
    V{v} = abs(randn(k, n_samples)) * 0.5 + 0.5;
    
    % 确保非零
    U{v} = max(U{v}, eps);
    V{v} = max(V{v}, eps);
    
    % 归一化
    col_norms = sqrt(sum(U{v}.^2, 1));
    col_norms(col_norms == 0) = 1;
    U{v} = bsxfun(@rdivide, U{v}, col_norms);
end

% 记录目标函数
obj = zeros(options.maxIter, 1);

% 主迭代循环
for iter = 1:options.maxIter
    for v = 1:n_views
        % 计算其他视图的平均表示（用于多样性约束）
        V_others = zeros(k, n_samples);
        for v2 = 1:n_views
            if v2 ~= v
                V_others = V_others + V{v2};
            end
        end
        if n_views > 1
            V_others = V_others / (n_views - 1);
        end
        
        % 更新 U^v
        numerator = X{v} * V{v}';
        denominator = U{v} * (V{v} * V{v}') + eps;
        U{v} = U{v} .* (numerator ./ denominator);
        
        % 数值稳定性处理
        U{v} = max(U{v}, eps);
        U{v}(isnan(U{v})) = eps;
        U{v}(isinf(U{v})) = 1;
        
        % 归一化
        col_norms = sqrt(sum(U{v}.^2, 1));
        col_norms(col_norms == 0) = 1;
        U{v} = bsxfun(@rdivide, U{v}, col_norms);
        
        % 更新 V^v (带多样性约束)
        numerator = U{v}' * X{v};
        denominator = U{v}' * U{v} * V{v} + lambda * V_others + eps;
        V{v} = V{v} .* (numerator ./ denominator);
        
        % 数值稳定性处理
        V{v} = max(V{v}, eps);
        V{v}(isnan(V{v})) = eps;
        V{v}(isinf(V{v})) = 1;
    end
    
    % 计算目标函数值
    obj(iter) = 0;
    for v = 1:n_views
        % 重构误差
        obj(iter) = obj(iter) + norm(X{v} - U{v} * V{v}, 'fro')^2;
        
        % 多样性项
        if n_views > 1
            for v2 = 1:n_views
                if v2 ~= v
                    obj(iter) = obj(iter) + lambda * norm(V{v} - V{v2}, 'fro')^2 / (n_views - 1);
                end
            end
        end
    end
    
    % 检查目标函数有效性
    if isnan(obj(iter)) || isinf(obj(iter))
        warning('DMF_MVC: 目标函数为NaN或Inf');
        obj = obj(1:iter);
        break;
    end
    
    % 显示进度
    if options.verbose && (mod(iter, 10) == 0 || iter == 1)
        fprintf('DMF-MVC - Iter %d: obj = %.6f\n', iter, obj(iter));
    end
    
    % 检查收敛
    if iter > 1 && abs(obj(iter) - obj(iter-1)) / (abs(obj(iter-1)) + eps) < options.tol
        if options.verbose
            fprintf('DMF-MVC converged at iteration %d\n', iter);
        end
        obj = obj(1:iter);
        break;
    end
end

% 融合所有视图的表示
H = zeros(k, n_samples);
for v = 1:n_views
    H = H + V{v};
end
H = H / n_views;

if iter == options.maxIter && options.verbose
    fprintf('DMF-MVC reached maximum iterations\n');
end

end