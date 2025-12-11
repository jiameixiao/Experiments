function [H, U, obj] = UDNMF(X, k, options)

% 参数设置
if nargin < 3
    options = struct();
end

if ~isfield(options, 'maxIter'), options.maxIter = 100; end
if ~isfield(options, 'tol'), options.tol = 1e-5; end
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

% 初始化共享的 H
rng(42);
H = abs(randn(k, n_samples)) * 0.5 + 0.5;
H = max(H, eps);

% 初始化每个视图的 U
U = cell(1, n_views);
for v = 1:n_views
    U{v} = abs(randn(n_features(v), k)) * 0.5 + 0.5;
    U{v} = max(U{v}, eps);
    
    % 列归一化
    col_norms = sqrt(sum(U{v}.^2, 1));
    col_norms(col_norms == 0) = 1;
    U{v} = bsxfun(@rdivide, U{v}, col_norms);
end

% 记录目标函数
obj = zeros(options.maxIter, 1);

% 主迭代循环
for iter = 1:options.maxIter
    % 更新所有视图的 U
    for v = 1:n_views
        % U^v = U^v .* (X^v * H') ./ (U^v * (H * H'))
        numerator = X{v} * H';
        denominator = U{v} * (H * H') + eps;
        U{v} = U{v} .* (numerator ./ denominator);
        
        % 数值稳定性处理
        U{v} = max(U{v}, eps);
        U{v}(isnan(U{v})) = eps;
        U{v}(isinf(U{v})) = 1;
        
        % 列归一化
        col_norms = sqrt(sum(U{v}.^2, 1));
        col_norms(col_norms == 0) = 1;
        U{v} = bsxfun(@rdivide, U{v}, col_norms);
    end
    
    % 更新共享的 H
    % H = H .* (sum_v U^v' * X^v) ./ (sum_v U^v' * U^v * H)
    numerator = zeros(k, n_samples);
    denominator = zeros(k, n_samples);
    
    for v = 1:n_views
        numerator = numerator + U{v}' * X{v};
        denominator = denominator + U{v}' * U{v} * H;
    end
    
    H = H .* (numerator ./ (denominator + eps));
    
    % 数值稳定性处理
    H = max(H, eps);
    H(isnan(H)) = eps;
    H(isinf(H)) = 1;
    
    % 计算目标函数值
    obj(iter) = 0;
    for v = 1:n_views
        obj(iter) = obj(iter) + norm(X{v} - U{v} * H, 'fro')^2;
    end
    
    % 检查目标函数是否有效
    if isnan(obj(iter)) || isinf(obj(iter))
        warning('UDNMF: 目标函数为NaN或Inf，停止迭代');
        obj = obj(1:iter);
        break;
    end
    
    % 显示进度
    if options.verbose && (mod(iter, 10) == 0 || iter == 1)
        fprintf('UDNMF - Iter %d: obj = %.6f\n', iter, obj(iter));
    end
    
    % 检查收敛
    if iter > 1 && abs(obj(iter) - obj(iter-1)) / (abs(obj(iter-1)) + eps) < options.tol
        if options.verbose
            fprintf('UDNMF converged at iteration %d\n', iter);
        end
        obj = obj(1:iter);
        break;
    end
end

if iter == options.maxIter && options.verbose
    fprintf('UDNMF reached maximum iterations\n');
end

% 最终检查
if any(isnan(H(:)))
    warning('UDNMF: 输出H包含NaN，使用随机初始化');
    H = abs(randn(k, n_samples)) * 0.5 + 0.5;
end

end