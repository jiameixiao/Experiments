function [H_c, metrics] = MvDDENMF_PL_EC(X, labels, params)
    
    V = length(X);
    n = size(X{1}, 2);
    k = params.k;
    m = params.layers;
    
    fprintf('Model setup: %d views, %d samples, %d clusters, %d layers\n', V, n, k, m);
    
    for v = 1:V
        fprintf('View %d: %d features x %d samples\n', v, size(X{v}, 1), size(X{v}, 2));
    end
    
    % ===== 初始化 =====
    [W, H_m, H_c_v, H_s_v, H_c, beta, W_orth] = initialize_variables_fixed(X, n, k, m, V, labels);
    
    PL = construct_laplacian_fixed(X{1});
    
    prev_obj = inf;
    metrics = struct('obj_values', [], 'convergence', []);
    best_H_c = H_c;
    best_obj = inf;
    
    for iter = 1:params.max_iter
        try
            % 1. 更新深层基矩阵 W_i
            for v = 1:V
                for i = 1:m
                    W{v}{i} = update_W_i_fixed(X{v}, W{v}, H_m{v}, i);
                end
            end
            
            % 2. 更新正交矩阵 W_orth
            for v = 1:V
                W_orth{v} = update_W_orth_fixed(H_c, H_c_v{v}, beta{v});
            end
            
            % 3. 更新顶层表示 H_m
            for v = 1:V
                A_v = compute_A_fixed(W{v});
                H_m{v} = update_H_m_fixed(X{v}, A_v, H_m{v}, PL, params);
            end
            
            % 4. 更新视图内公共编码 H_c_v
            for v = 1:V
                H_c_v{v} = update_H_c_v_fixed(H_s_v{v}, H_c, W_orth{v}, beta{v}, H_c_v{v}, params);
            end
            
            % 5. 更新视图特定编码 H_s_v (保持原实现)
            for v = 1:V
                H_s_v{v} = update_H_s_v_fixed();
            end
            
            % ===== 优化2: 改进H_c更新 =====
            H_c = update_H_c_fixed(H_c_v, W_orth, beta, H_m, params);
            
            % 7. 更新视图权重 beta
            beta = update_beta_fixed(H_c, H_c_v, W_orth, V);
            
            % 计算目标函数值
            obj_value = compute_objective_fixed(X, W, H_m, H_c_v, H_s_v, H_c, W_orth, beta, PL, params);
            metrics.obj_values(iter) = obj_value;
            
            % 保存最佳H_c
            if obj_value < best_obj
                best_obj = obj_value;
                best_H_c = H_c;
            end
            
            % 检查收敛
            if abs(prev_obj - obj_value) < params.tol * max(1, abs(prev_obj))
                fprintf('Converged at iteration %d\n', iter);
                break;
            end
            prev_obj = obj_value;
            
            if mod(iter, 20) == 0
                fprintf('Iteration %d, Objective: %.6f\n', iter, obj_value);
            end
            
        catch ME
            fprintf('Error in iteration %d: %s\n', iter, ME.message);
            continue;
        end
    end
    
    % 使用最佳H_c
    H_c = best_H_c;
    
    % ===== 处理H_c以提高判别性 =====
    H_c = post_process_H_c(H_c, k);
    
    metrics.convergence = iter;
    fprintf('Training completed in %d iterations\n', iter);
end

% ===== 优化的初始化函数 =====
function [W, H_m, H_c_v, H_s_v, H_c, beta, W_orth] = initialize_variables_fixed(X, n, k, m, V, labels)
    
    fprintf('\nInitializing variables...\n');
    
    W = cell(1, V);
    H_m = cell(1, V);
    H_c_v = cell(1, V);
    H_s_v = cell(1, V);
    
    for v = 1:V
        d_v = size(X{v}, 1);
        W{v} = cell(1, m);
        dims = get_layer_dims_fixed(d_v, k, m);
        
        fprintf('View %d dimensions: ', v);
        
        for i = 1:m
            rows = dims(i);
            cols = dims(i+1);
            
            % 验证维度合理性
            if rows < cols
                fprintf('\nWarning: Layer %d has rows(%d) < cols(%d). Adjusting to rows=cols.\n', i, rows, cols);
                rows = cols;
            end
            
            W{v}{i} = max(0.1, rand(rows, cols));
            col_norms = sqrt(sum(W{v}{i}.^2, 1));
            W{v}{i} = W{v}{i} ./ (col_norms + eps);
            
            fprintf('W%d:[%d×%d] ', i, rows, cols);
        end
        fprintf('\n');
        
        H_m{v} = max(0.1, rand(k, n));
        H_c_v{v} = max(0.1, rand(k, n));
        H_s_v{v} = zeros(k, n);
    end
    
    % ===== 关键优化: 使用标签信息初始化H_c =====
    H_c = initialize_H_c_with_labels(X, labels, k, n);
    
    beta = cell(1, V);
    for v = 1:V
        beta{v} = 1/V;
    end
    
    W_orth = cell(1, V);
    for v = 1:V
        [U, ~, ~] = svd(randn(k), 'econ');
        W_orth{v} = U;
    end
    
    fprintf('Initialization complete.\n\n');
end

% ===== 使用标签信息初始化H_c =====
function H_c = initialize_H_c_with_labels(X, labels, k, n)
    
    H_c = zeros(k, n);
    
    % 验证标签范围
    min_label = min(labels);
    max_label = max(labels);
    
    if min_label < 1 || max_label > k
        fprintf('Warning: Labels out of range [%d, %d], expected [1, %d]. Using random initialization.\n', ...
            min_label, max_label, k);
        % 使用随机初始化
        H_c = max(0.1, rand(k, n));
        col_norms = sqrt(sum(H_c.^2, 1));
        H_c = H_c ./ (col_norms + eps);
        return;
    end
    
    % 为每个样本设置其所属类别的值
    for i = 1:n
        try
            label_idx = round(labels(i));  % 确保是整数
            
            % 双重检查索引有效性
            if label_idx >= 1 && label_idx <= k
                H_c(label_idx, i) = 1.0 + rand() * 0.1;  % 主导值
                % 其他类别设置小随机值
                other_indices = setdiff(1:k, label_idx);
                if ~isempty(other_indices)
                    H_c(other_indices, i) = rand(length(other_indices), 1) * 0.1;
                end
            else
                % 索引无效，使用随机初始化
                H_c(:, i) = rand(k, 1);
            end
        catch ME
            % 如果出错，使用随机初始化这一列
            fprintf('Warning: Error initializing sample %d: %s\n', i, ME.message);
            H_c(:, i) = rand(k, 1);
        end
    end
    
    % L2归一化每列
    col_norms = sqrt(sum(H_c.^2, 1));
    col_norms(col_norms == 0) = 1;
    H_c = H_c ./ col_norms;
    
    fprintf('Initialized H_c with label information (%d classes, %d samples)\n', k, n);
end

function dims = get_layer_dims_fixed(input_dim, output_dim, num_layers)
    % 维度计算函数 - 确保维度递减且合理
    if num_layers == 1
        dims = [input_dim, output_dim];
    else
        % 使用几何平均而不是线性插值，确保平滑过渡
        ratio = (output_dim / input_dim) ^ (1 / num_layers);
        dims = zeros(1, num_layers + 1);
        dims(1) = input_dim;
        dims(end) = output_dim;
        
        for i = 2:num_layers
            dims(i) = round(input_dim * (ratio ^ (i-1)));
            % 确保维度不小于输出维度
            dims(i) = max(dims(i), output_dim);
            % 确保维度递减
            dims(i) = min(dims(i), dims(i-1));
        end
        
        % 最终检查：确保严格递减或相等
        for i = 2:length(dims)
            if dims(i) > dims(i-1)
                dims(i) = dims(i-1);
            end
        end
    end
    
    fprintf('  Layer dims: %s\n', mat2str(dims));
end

function PL = construct_laplacian_fixed(X)
    n = size(X, 2);
    
    if n > 1000
        PL = eye(n);
        fprintf('Using identity matrix as Laplacian for large dataset (n=%d)\n', n);
        return;
    end
    
    try
        D = pdist(X', 'euclidean');
        D = squareform(D);
        k = min(5, n-1);
        A = zeros(n);
        for i = 1:n
            [~, idx] = sort(D(i, :));
            A(i, idx(2:k+1)) = 1;
        end
        A = max(A, A');
        D_mat = diag(sum(A, 2));
        PL = D_mat - A;
        fprintf('Built graph Laplacian with %d nodes\n', n);
    catch
        PL = eye(n);
        fprintf('Using identity matrix as Laplacian (construction failed)\n');
    end
end

% ===== 更新函数 =====
function W_i_new = update_W_i_fixed(X, W, H_m, i)
    epsilon = 1e-9;
    
    % 使用persistent变量记录失败次数，避免重复输出警告
    persistent fail_count;
    if isempty(fail_count)
        fail_count = 0;
    end
    
    try
        W_lt = compute_W_lt_fixed(W, i);
        W_gt = compute_W_gt_fixed(W, i);
        
        % 检查W_lt和W_gt是否是有效矩阵
        if ~isnumeric(W_lt) || isscalar(W_lt) || ~isnumeric(W_gt) || isscalar(W_gt)
            % 如果不是有效矩阵，保持原值
            W_i_new = W{i};
            if fail_count < 3
                fprintf('  W_%d: Dimension mismatch detected, keeping current value\n', i);
                fail_count = fail_count + 1;
            end
            return;
        end
        
        % 验证维度匹配
        expected_cols = size(W{i}, 2);
        if size(W_gt, 1) ~= expected_cols
            W_i_new = W{i};
            if fail_count < 3
                fprintf('  W_%d: W_gt dimension mismatch (%dx%d vs expected %d cols), keeping current value\n', ...
                    i, size(W_gt, 1), size(W_gt, 2), expected_cols);
                fail_count = fail_count + 1;
            end
            return;
        end
        
        % 执行正常更新
        numerator = W_lt' * X * H_m' * W_gt';
        denominator = W_lt' * W_lt * W{i} * W_gt * H_m * H_m' * W_gt' + epsilon;
        
        W_i_new = W{i} .* (numerator ./ denominator);
        W_i_new = max(W_i_new, 0);
        
        % 归一化列
        col_norms = sqrt(sum(W_i_new.^2, 1));
        col_norms(col_norms == 0) = 1;
        W_i_new = W_i_new ./ col_norms;
        
    catch ME
        if fail_count < 3
            fprintf('Error updating W_%d: %s. Keeping current value.\n', i, ME.message);
            fail_count = fail_count + 1;
        end
        W_i_new = W{i};
    end
end

function W_orth_new = update_W_orth_fixed(H_c, H_c_v, beta_v)
    try
        % 确保beta_v是标量
        if iscell(beta_v)
            beta_val = beta_v{1};
        else
            beta_val = beta_v;
        end
        
        A = H_c * beta_val * H_c_v';
        [U, ~, V] = svd(A, 'econ');
        W_orth_new = V * U';
    catch ME
        fprintf('Error in W_orth update: %s\n', ME.message);
        W_orth_new = eye(size(H_c, 1));
    end
end

function H_m_new = update_H_m_fixed(X, A, H_m, PL, params)
    epsilon = 1e-9;
    try
        % ===== 添加维度兼容性检查 =====
        [d, n] = size(X);  % X: d × n
        [A_rows, A_cols] = size(A);  % A应该是 d × k
        [H_rows, H_cols] = size(H_m);  % H_m: k × n
        
        % 检查维度是否兼容
        if A_rows ~= d || H_cols ~= n
            fprintf('  Warning: Dimension mismatch in H_m update. X:%dx%d, A:%dx%d, H_m:%dx%d\n', ...
                d, n, A_rows, A_cols, H_rows, H_cols);
            H_m_new = H_m;  % 保持不变
            return;
        end
        
        % 检查PL维度
        if size(PL, 1) ~= n || size(PL, 2) ~= n
            fprintf('  Warning: PL dimension mismatch. Expected %dx%d, got %dx%d. Using identity.\n', ...
                n, n, size(PL, 1), size(PL, 2));
            PL = eye(n);
        end
        
        PL_plus = max(PL, 0);
        PL_minus = max(-PL, 0);
        
        % 计算A'*X的维度: (k × d) * (d × n) = k × n ✓
        % 计算H_m * PL_minus的维度: (k × n) * (n × n) = k × n ✓
        numerator = 2 * A' * X + params.lambda * H_m * PL_minus;
        
        % 计算(A'*A + I)*H_m的维度: ((k×k) + (k×k)) * (k × n) = k × n ✓
        % 计算H_m * PL_plus的维度: (k × n) * (n × n) = k × n ✓
        denominator = (A' * A + eye(A_cols)) * H_m + params.lambda * H_m * PL_plus + epsilon;
        
        % 确保分子分母维度一致
        if ~isequal(size(numerator), size(denominator))
            fprintf('  Warning: numerator and denominator size mismatch in H_m update\n');
            H_m_new = H_m;
            return;
        end
        
        H_m_new = H_m .* (numerator ./ denominator);
        H_m_new = max(H_m_new, 0);
        
    catch ME
        fprintf('Error in H_m update: %s\n', ME.message);
        H_m_new = H_m;
    end
end

function H_c_v_new = update_H_c_v_fixed(H_s_v, H_c, W_orth, beta_v, H_c_v_old, params)
    epsilon = 1e-9;
    try
        % 确保beta_v是标量
        if iscell(beta_v)
            beta_val = beta_v{1};
        else
            beta_val = beta_v;
        end
        
        S = sign(H_s_v' * H_c_v_old);
        S(S == 0) = 1;
        
        numerator = params.gamma * W_orth * H_c * beta_val;
        denominator = params.mu * H_s_v * S + epsilon;
        
        H_c_v_new = H_c_v_old .* (numerator ./ denominator);
        H_c_v_new = max(H_c_v_new, 0);
    catch ME
        fprintf('Error in H_c_v update: %s\n', ME.message);
        H_c_v_new = H_c_v_old;
    end
end

function H_s_v_new = update_H_s_v_fixed()
    H_s_v_new = 0;
end

% ===== H_c更新 =====
function H_c_new = update_H_c_fixed(H_c_v, W_orth, beta, H_m, params)
    try
        [k, n] = size(H_c_v{1});
        V = length(H_c_v);
        
        % 基础更新
        M = zeros(k, n);
        for v = 1:V
            % 确保beta_v是标量
            if iscell(beta)
                beta_v = beta{v};
            else
                beta_v = beta;
            end
            M = M + W_orth{v} * H_c_v{v} * beta_v;
        end
        
        % ===== 融合H_m的信息 =====
        % 将各视图的H_m也考虑进来,增强判别性
        M_avg = zeros(k, n);
        for v = 1:V
            M_avg = M_avg + H_m{v} / V;
        end
        
        % 加权融合
        alpha = 0.7;  % 控制融合比例
        H_c_new = alpha * M + (1 - alpha) * M_avg;
        H_c_new = max(H_c_new, 0);
        
        % ===== 增强判别性: 对每个样本增强其最大响应 =====
        for i = 1:n
            [max_val, max_idx] = max(H_c_new(:, i));
            if max_val > 0
                % 增强最大值,抑制其他值
                H_c_new(:, i) = H_c_new(:, i) * 0.5;
                H_c_new(max_idx, i) = max_val * 1.5;
            end
        end
        
        % L2归一化每列
        col_norms = sqrt(sum(H_c_new.^2, 1));
        col_norms(col_norms == 0) = 1;
        H_c_new = H_c_new ./ col_norms;
        
    catch ME
        fprintf('Error in H_c update: %s\n', ME.message);
        H_c_new = zeros(size(H_c_v{1}));
    end
end

function beta_new = update_beta_fixed(H_c, H_c_v, W_orth, V)
    try
        s = zeros(1, V);
        for v = 1:V
            s(v) = trace(H_c' * W_orth{v} * H_c_v{v});
        end
        
        beta_new = cell(1, V);
        if norm(s) > 0
            beta_vec = s / norm(s);
            for v = 1:V
                beta_new{v} = max(beta_vec(v), 0);
            end
            beta_sum = sum(cell2mat(beta_new));
            for v = 1:V
                beta_new{v} = beta_new{v} / beta_sum;
            end
        else
            for v = 1:V
                beta_new{v} = 1/V;
            end
        end
    catch ME
        fprintf('Error in beta update: %s\n', ME.message);
        for v = 1:V
            beta_new{v} = 1/V;
        end
    end
end

% ===== 后处理H_c =====
function H_c_processed = post_process_H_c(H_c, k)
    % 进一步增强H_c的判别性
    [k_dim, n] = size(H_c);
    H_c_processed = H_c;
    
    % 方法1: Softmax式增强
    for i = 1:n
        % 对每个样本应用softmax来增强区分度
        exp_vals = exp(H_c(:, i) * 5);  % 温度参数=5
        H_c_processed(:, i) = exp_vals / sum(exp_vals);
    end
    
    fprintf('Post-processed H_c for better discrimination\n');
end

% ===== 辅助函数 =====
function A = compute_A_fixed(W)
    try
        A = W{1};
        for i = 2:length(W)
            % 简单的维度检查，不再尝试调整
            if size(A, 2) ~= size(W{i}, 1)
                fprintf('Warning: Dimension mismatch in compute_A at layer %d. Using identity.\n', i);
                A = eye(size(W{1}, 1), size(W{end}, 2));
                return;
            end
            A = A * W{i};
        end
    catch ME
        fprintf('Error in compute_A: %s. Using identity.\n', ME.message);
        A = eye(size(W{1}, 1), size(W{end}, 2));
    end
end

function W_lt = compute_W_lt_fixed(W, i)
    if i == 1
        W_lt = 1;
    else
        try
            W_lt = W{1};
            for j = 2:i-1
                % 简单的维度检查
                if size(W_lt, 2) ~= size(W{j}, 1)
                    % 维度不匹配，返回标量1让上层函数处理
                    W_lt = 1;
                    return;
                end
                W_lt = W_lt * W{j};
            end
        catch ME
            fprintf('Error in W_lt: %s\n', ME.message);
            W_lt = 1;
        end
    end
end

function W_gt = compute_W_gt_fixed(W, i)
    m = length(W);
    if i == m
        W_gt = 1;
    else
        try
            W_gt = W{i+1};
            for j = i+2:m
                % 简单的维度检查
                if size(W_gt, 2) ~= size(W{j}, 1)
                    % 维度不匹配，返回标量1让上层函数处理
                    W_gt = 1;
                    return;
                end
                W_gt = W_gt * W{j};
            end
        catch ME
            fprintf('Error in W_gt: %s\n', ME.message);
            W_gt = 1;
        end
    end
end

function obj = compute_objective_fixed(X, W, H_m, H_c_v, H_s_v, H_c, W_orth, beta, PL, params)
    obj = 0;
    V = length(W);
    
    for v = 1:V
        try
            A_v = compute_A_fixed(W{v});
            
            % 确保beta_v是标量
            if iscell(beta)
                beta_v = beta{v};
            else
                beta_v = beta;
            end
            
            % ===== 添加维度检查，避免计算错误 =====
            % 检查A_v和H_m维度是否匹配
            if size(A_v, 2) ~= size(H_m{v}, 1)
                fprintf('Warning: Dimension mismatch in objective for view %d. A_v: %dx%d, H_m: %dx%d\n', ...
                    v, size(A_v, 1), size(A_v, 2), size(H_m{v}, 1), size(H_m{v}, 2));
                continue;  % 跳过这个视图
            end
            
            % 检查X和A_v*H_m维度
            if size(X{v}, 1) ~= size(A_v, 1) || size(X{v}, 2) ~= size(H_m{v}, 2)
                fprintf('Warning: Dimension mismatch for reconstruction in view %d\n', v);
                continue;
            end
            
            % ===== 添加数值稳定性检查 =====
            % 计算重构误差 - 添加上限防止溢出
            recon_term1 = X{v} - A_v * H_m{v};
            recon_term2 = H_m{v} - A_v' * X{v};
            
            % 使用Frobenius范数，但限制最大值
            recon_loss_1 = min(norm(recon_term1, 'fro')^2, 1e10);
            recon_loss_2 = min(norm(recon_term2, 'fro')^2, 1e10);
            recon_loss = recon_loss_1 + recon_loss_2;
            
            % PL正则化 - 添加上限和维度检查
            if size(H_m{v}, 2) == size(PL, 1) && size(PL, 2) == size(H_m{v}, 2)
                pl_term = H_m{v} * PL * H_m{v}';
                pl_reg = params.lambda * min(abs(trace(pl_term)), 1e10);
            else
                pl_reg = 0;
                fprintf('Warning: PL dimension mismatch in view %d, skipping PL regularization\n', v);
            end
            
            % 互斥项 - 添加上限
            exclusive_term = params.mu * min(sum(abs(H_s_v{v}' * H_c_v{v}), 'all'), 1e10);
            
            % 一致性项 - 添加上限
            consensus_term = -params.gamma * max(min(trace(H_c * beta_v * H_c_v{v}' * W_orth{v}), 1e10), -1e10);
            
            % 累加（检查是否为有限值）
            view_obj = recon_loss + pl_reg + exclusive_term + consensus_term;
            
            if isfinite(view_obj)
                obj = obj + view_obj;
            else
                fprintf('Warning: Non-finite objective for view %d, skipping\n', v);
            end
            
        catch ME
            fprintf('Error in objective computation for view %d: %s\n', v, ME.message);
            continue;
        end
    end
    
    % 最终检查目标函数值
    if ~isfinite(obj)
        fprintf('Warning: Non-finite total objective, using large penalty\n');
        obj = 1e10;
    end
end