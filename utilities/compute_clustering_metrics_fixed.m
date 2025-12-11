function [acc, nmi, purity] = compute_clustering_metrics_fixed(H, true_labels, k)
    
    % 确保输入格式正确
    true_labels = double(true_labels(:));
    
    % 检查H的维度
    if size(H, 2) ~= length(true_labels)
        fprintf('Warning: H matrix (%dx%d) and labels (%d) have incompatible dimensions\n', ...
            size(H, 1), size(H, 2), length(true_labels));
        min_len = min(size(H, 2), length(true_labels));
        H = H(:, 1:min_len);
        true_labels = true_labels(1:min_len);
    end
    
    n_samples = size(H, 2);
    if k > n_samples
        fprintf('Warning: Number of clusters (%d) exceeds number of samples (%d)\n', k, n_samples);
        k = n_samples;
    end
    
    % L2归一化每个样本的特征向量
    H_norm = H';  % 转置为 n×k
    row_norms = sqrt(sum(H_norm.^2, 2));
    row_norms(row_norms == 0) = 1;
    H_norm = H_norm ./ row_norms;
    
    max_attempts = 3;
    pred_labels = [];
    
    for attempt = 1:max_attempts
        try
            if attempt == 1
                pred_labels = kmeans(H_norm, k, ...
                    'Replicates', 10, ...
                    'MaxIter', 200, ...
                    'Distance', 'cosine', ...
                    'Display', 'off', ...
                    'EmptyAction', 'singleton');
                break;
            elseif attempt == 2
                fprintf('Retry with euclidean distance...\n');
                pred_labels = kmeans(H_norm, k, ...
                    'Replicates', 10, ...
                    'MaxIter', 200, ...
                    'Distance', 'sqeuclidean', ...
                    'Display', 'off', ...
                    'EmptyAction', 'drop');
                break;
            else
                fprintf('Retry with original H transpose...\n');
                pred_labels = kmeans(H', k, ...
                    'Replicates', 5, ...
                    'MaxIter', 100, ...
                    'Display', 'off');
                break;
            end
        catch ME
            fprintf('Attempt %d failed: %s\n', attempt, ME.message);
            if attempt == max_attempts
                pred_labels = simple_spectral_clustering(H_norm, k);
            end
        end
    end
    
    if isempty(pred_labels)
        fprintf('Using random assignment as last resort.\n');
        pred_labels = randi(k, length(true_labels), 1);
    end
    
    % 确保长度一致
    if length(pred_labels) ~= length(true_labels)
        min_len = min(length(pred_labels), length(true_labels));
        pred_labels = pred_labels(1:min_len);
        true_labels = true_labels(1:min_len);
    end
    
    % ===== 使用完整的匈牙利算法计算ACC =====
    fprintf('\n--- Computing ACC with Hungarian Algorithm ---\n');
    acc = compute_acc_hungarian(true_labels, pred_labels);
    
    % ===== NMI计算 =====
    fprintf('--- Computing NMI ---\n');
    nmi = compute_nmi(true_labels, pred_labels);
    
    % ===== Purity计算 =====
    fprintf('--- Computing Purity ---\n');
    purity = compute_purity_fixed(true_labels, pred_labels);
    
    fprintf('\nFinal Metrics: ACC=%.4f, NMI=%.4f, Purity=%.4f\n', acc, nmi, purity);
end

%% ===== 完整的匈牙利算法实现 =====
function acc = compute_acc_hungarian(true_labels, pred_labels)
    % 使用完整匈牙利算法计算聚类准确率
 
    [true_labels_mapped, n_true] = remap_labels(true_labels);
    [pred_labels_mapped, n_pred] = remap_labels(pred_labels);
    
    % 构建代价矩阵（混淆矩阵）
    C = zeros(n_true, n_pred);
    for i = 1:length(true_labels_mapped)
        C(true_labels_mapped(i), pred_labels_mapped(i)) = ...
            C(true_labels_mapped(i), pred_labels_mapped(i)) + 1;
    end
    
    fprintf('  Confusion matrix size: %dx%d\n', size(C, 1), size(C, 2));
    fprintf('  Total samples: %d\n', sum(C(:)));
    
    max_val = max(C(:));
    cost_matrix = max_val - C;
    
    % 调用完整的匈牙利算法
    assignment = hungarian_algorithm_complete(cost_matrix);
    
    % 计算匹配的样本数
    matched_count = 0;
    for i = 1:length(assignment)
        if assignment(i) > 0 && assignment(i) <= n_pred
            matched_count = matched_count + C(i, assignment(i));
            fprintf('  Class %d -> Cluster %d: %d samples\n', ...
                i, assignment(i), C(i, assignment(i)));
        end
    end
    
    acc = matched_count / length(true_labels);
    fprintf('  Matched: %d/%d samples\n', matched_count, length(true_labels));
end

%% ===== Purity计算 =====
function purity = compute_purity_fixed(true_labels, pred_labels)

    try
        % 获取唯一的预测簇标签
        unique_pred = unique(pred_labels);
        n_pred = length(unique_pred);
        
        total_samples = length(pred_labels);
        purity_sum = 0;
        
        fprintf('  Computing purity for %d clusters:\n', n_pred);
        
        for i = 1:n_pred
            cluster_id = unique_pred(i);
            
            % 找到属于当前簇的所有样本
            cluster_mask = (pred_labels == cluster_id);
            cluster_size = sum(cluster_mask);
            
            if cluster_size == 0
                continue;
            end
            
            % 获取这个簇中的真实标签
            true_labels_in_cluster = true_labels(cluster_mask);
            
            % 找到这个簇中最频繁的真实类别
            unique_true_in_cluster = unique(true_labels_in_cluster);
            max_count = 0;
            dominant_class = 0;
            
            for j = 1:length(unique_true_in_cluster)
                count = sum(true_labels_in_cluster == unique_true_in_cluster(j));
                if count > max_count
                    max_count = count;
                    dominant_class = unique_true_in_cluster(j);
                end
            end
            
            % 该簇的纯度贡献
            cluster_purity = max_count / cluster_size;
            purity_sum = purity_sum + max_count;
            
            fprintf('    Cluster %d: %d samples, dominant class=%d (%d samples, purity=%.4f)\n', ...
                cluster_id, cluster_size, dominant_class, max_count, cluster_purity);
        end
        
        % 总体纯度
        purity = purity_sum / total_samples;
        
        fprintf('  Overall Purity: %.4f (sum=%d, total=%d)\n', purity, purity_sum, total_samples);
        
    catch ME
        fprintf('  Purity calculation failed: %s\n', ME.message);
        purity = 0;
    end
end

%% ===== 完整的匈牙利算法 =====
function assignment = hungarian_algorithm_complete(cost_matrix)

    [n_rows, n_cols] = size(cost_matrix);
    
    % 如果是空矩阵，返回空分配
    if n_rows == 0 || n_cols == 0
        assignment = [];
        return;
    end
    
    % 确保矩阵是方阵（补零）
    if n_rows ~= n_cols
        max_dim = max(n_rows, n_cols);
        cost_padded = zeros(max_dim);
        cost_padded(1:n_rows, 1:n_cols) = cost_matrix;
        cost_matrix = cost_padded;
        padded = true;
    else
        padded = false;
    end
    
    n = size(cost_matrix, 1);
    
    % 步骤1：行归约
    for i = 1:n
        min_val = min(cost_matrix(i, :));
        cost_matrix(i, :) = cost_matrix(i, :) - min_val;
    end
    
    % 步骤2：列归约
    for j = 1:n
        min_val = min(cost_matrix(:, j));
        cost_matrix(:, j) = cost_matrix(:, j) - min_val;
    end
    
    % 初始化
    row_covered = false(1, n);
    col_covered = false(1, n);
    starred = false(n); 
    primed = false(n);       
    % 步骤3：初始化starred zeros
    for i = 1:n
        for j = 1:n
            if cost_matrix(i, j) == 0 && ~row_covered(i) && ~col_covered(j)
                starred(i, j) = true;
                row_covered(i) = true;
                col_covered(j) = true;
            end
        end
    end
    
    % 清除覆盖
    row_covered(:) = false;
    col_covered(:) = false;
    
    % 主循环
    max_iter = n * n;  % 防止无限循环
    iter = 0;
    
    while iter < max_iter
        iter = iter + 1;
        
        % 步骤4：覆盖包含starred zero的列
        for j = 1:n
            if any(starred(:, j))
                col_covered(j) = true;
            end
        end
        
        % 检查是否完成
        if sum(col_covered) >= n_rows
            break;
        end
        
        % 步骤5：寻找未覆盖的零
        while true

            [row, col] = find_uncovered_zero(cost_matrix, row_covered, col_covered);
            
            if row == 0

                min_val = find_min_uncovered(cost_matrix, row_covered, col_covered);

                for i = 1:n
                    for j = 1:n
                        if ~row_covered(i) && ~col_covered(j)
                            cost_matrix(i, j) = cost_matrix(i, j) - min_val;
                        end
                    end
                end
                
                % 覆盖交叉点的元素加上最小值
                for i = 1:n
                    for j = 1:n
                        if row_covered(i) && col_covered(j)
                            cost_matrix(i, j) = cost_matrix(i, j) + min_val;
                        end
                    end
                end
                
                continue;
            end
            
            primed(row, col) = true;
            
            star_col = find(starred(row, :), 1);
            
            if isempty(star_col)
                augment_path(starred, primed, row, col);
                primed(:) = false;
                row_covered(:) = false;
                col_covered(:) = false;
                
                break;
            else
                row_covered(row) = true;
                col_covered(star_col) = false;
            end
        end
    end
    
    % 提取分配结果
    assignment = zeros(1, n_rows);
    for i = 1:n_rows
        cols = find(starred(i, :));
        if ~isempty(cols)
            assignment(i) = cols(1);
        end
    end
    
    % 如果补零了，需要处理
    if padded
        assignment = assignment(1:n_rows);
        assignment(assignment > n_cols) = 0;
    end
end

function [row, col] = find_uncovered_zero(cost_matrix, row_covered, col_covered)
    % 找到第一个未覆盖的零
    n = size(cost_matrix, 1);
    row = 0;
    col = 0;
    
    for i = 1:n
        if row_covered(i)
            continue;
        end
        for j = 1:n
            if col_covered(j)
                continue;
            end
            if abs(cost_matrix(i, j)) < 1e-10
                row = i;
                col = j;
                return;
            end
        end
    end
end

function min_val = find_min_uncovered(cost_matrix, row_covered, col_covered)
    % 找到未覆盖元素中的最小值
    n = size(cost_matrix, 1);
    min_val = inf;
    
    for i = 1:n
        if row_covered(i)
            continue;
        end
        for j = 1:n
            if col_covered(j)
                continue;
            end
            if cost_matrix(i, j) < min_val
                min_val = cost_matrix(i, j);
            end
        end
    end
end

function starred = augment_path(starred, primed, row, col)
    % 沿着增广路径翻转starred和primed
    path = [row, col];
    
    while true
        % 在这一列找starred zero
        star_row = find(starred(:, col), 1);
        if isempty(star_row)
            break;
        end
        
        path = [path; star_row, col];
        
        % 在这一行找primed zero
        prime_col = find(primed(star_row, :), 1);
        if isempty(prime_col)
            break;
        end
        
        path = [path; star_row, prime_col];
        col = prime_col;
    end
    
    % 翻转路径：unstar starred zeros, star primed zeros
    for i = 1:size(path, 1)
        r = path(i, 1);
        c = path(i, 2);
        if starred(r, c)
            starred(r, c) = false;
        else
            starred(r, c) = true;
        end
    end
end

%% ===== 辅助函数 =====
function [labels_mapped, n_unique] = remap_labels(labels)
    % 将标签重新映射为1到n的连续整数
    unique_labels = unique(labels);
    n_unique = length(unique_labels);
    labels_mapped = zeros(size(labels));
    
    for i = 1:n_unique
        labels_mapped(labels == unique_labels(i)) = i;
    end
end

function nmi = compute_nmi(true_labels, pred_labels)
    % 计算归一化互信息
    try
        % ===== 检查类别数 =====
        n_true_classes = length(unique(true_labels));
        n_pred_classes = length(unique(pred_labels));
        
        if n_true_classes == 1 && n_pred_classes == 1
            fprintf('  NMI: 1.0000 (only 1 class, perfect agreement)\n');
            nmi = 1.0;
            return;
        end
        
        if n_true_classes == 1 || n_pred_classes == 1
            fprintf('  NMI: 0.0000 (one partition has only 1 class)\n');
            nmi = 0.0;
            return;
        end
        
        C = confusionmat(true_labels, pred_labels);
        joint_prob = C / sum(C(:));
        
        p_true = sum(joint_prob, 2);
        p_pred = sum(joint_prob, 1);
        
        H_true = -sum(p_true(p_true > 0) .* log2(p_true(p_true > 0)));
        H_pred = -sum(p_pred(p_pred > 0) .* log2(p_pred(p_pred > 0)));
        
        MI = 0;
        for i = 1:size(joint_prob, 1)
            for j = 1:size(joint_prob, 2)
                if joint_prob(i, j) > 0
                    MI = MI + joint_prob(i, j) * ...
                        log2(joint_prob(i, j) / (p_true(i) * p_pred(j)));
                end
            end
        end
        
        if H_true + H_pred > 0
            nmi = 2 * MI / (H_true + H_pred);
        else
            nmi = 0;
        end
        
        fprintf('  NMI: %.4f (MI=%.4f, H_true=%.4f, H_pred=%.4f)\n', ...
            nmi, MI, H_true, H_pred);
    catch ME
        fprintf('  NMI calculation failed: %s\n', ME.message);
        nmi = 0;
    end
end

function labels = simple_spectral_clustering(X, k)
    % 简单谱聚类备用方案
    n = size(X, 1);
    
    try
        S = X * X';
        S = max(S, 0);
        D = diag(sum(S, 2));
        D_sqrt_inv = diag(1 ./ (sqrt(diag(D)) + eps));
        L = eye(n) - D_sqrt_inv * S * D_sqrt_inv;
        
        [V, ~] = eigs(L, k, 'smallestabs');
        V_norm = V ./ (sqrt(sum(V.^2, 2)) + eps);
        
        labels = kmeans(V_norm, k, 'Replicates', 3, 'MaxIter', 50, 'Display', 'off');
    catch
        labels = randi(k, n, 1);
    end
end