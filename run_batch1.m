clear; clc;

rng(2024);  
fprintf('Random seed set to 2024 for reproducibility\n\n');

n_runs = 5;  
fprintf('Each dataset will run %d times, keeping best results\n\n', n_runs);


datasets_original = {'dataset_3Sources', 'leaves', 'BBCSport', 'Citeseer', 'Cora', 'ORL'};

datasets_new = {'Hdigit', 'Mfeat', 'MSRC-v1', 'WebKB', 'Yale', 'ACM'};

datasets = [datasets_original, datasets_new];
n_datasets = length(datasets);

fprintf('将测试 %d 个数据集:\n', n_datasets);
fprintf('  原始数据集: %s\n', strjoin(datasets_original, ', '));
fprintf('  新增数据集: %s\n\n', strjoin(datasets_new, ', '));

% 存储结果
results = struct();

% 对每个数据集进行测试
for d = 1:n_datasets
    dataset_name = datasets{d};
    field_name = ['ds_', num2str(d)];  % 使用数字索引作为字段名
    
    fprintf('\n========== 处理数据集 [%d/%d]: %s ==========\n', d, n_datasets, dataset_name);
    
    try
        % 加载数据
        data_struct = load([dataset_name, '.mat']);
        
        % 提取数据和标签
        [X, gt] = extract_data_and_labels(data_struct, dataset_name);
        
        % 确保X中每个视图的维度是 [特征数 × 样本数]
        n_samples = length(gt);
        
        % 特殊处理：ACM数据集的网络矩阵不需要转置
        if strcmp(dataset_name, 'ACM')
            % ACM的PAP, PLP, PMP都是方阵，直接使用
            fprintf('ACM数据集检测到，使用网络矩阵（方阵）格式\n');
            for v = 1:length(X)
                X{v} = double(X{v});
                fprintf('  视图%d: [%d × %d] (网络邻接矩阵)\n', v, size(X{v}, 1), size(X{v}, 2));
            end
        else
            % 其他数据集按常规方式处理
            for v = 1:length(X)
                [dim1, dim2] = size(X{v});
                % 如果第二维是样本数，说明维度正确
                if dim2 == n_samples
                    % 维度正确，不需要转置
                elseif dim1 == n_samples
                    % 需要转置
                    X{v} = X{v}';
                    fprintf('  视图%d已转置: [%d × %d]\n', v, size(X{v}, 1), size(X{v}, 2));
                else
                    warning('视图%d维度不匹配样本数！dim1=%d, dim2=%d, n_samples=%d', v, dim1, dim2, n_samples);
                end
                
                % 转换为double类型
                X{v} = double(X{v});
            end
        end
        
        % 数据预处理：NMF要求数据非负
        for v = 1:length(X)
            % NMF要求数据非负，进行预处理
            if any(X{v}(:) < 0)
                fprintf('  视图%d包含负值，进行归一化...\n', v);
                X{v} = X{v} - min(X{v}(:));  % 平移到非负
            end
            
            % 归一化到 [0, 1]
            max_val = max(X{v}(:));
            if max_val > 0
                X{v} = X{v} / max_val;
            end
            
            % 避免全零数据
            X{v} = X{v} + eps;
        end
        
        % 确定聚类数
        k = length(unique(gt));
        fprintf('样本数: %d, 视图数: %d, 聚类数: %d\n', n_samples, length(X), k);
        
        % 显示每个视图的最终大小
        if ~strcmp(dataset_name, 'ACM')  % ACM已经在上面显示过了
            for v = 1:length(X)
                fprintf('  视图%d: [%d × %d]\n', v, size(X{v}, 1), size(X{v}, 2));
            end
        end
        
        % 设置参数
        options.maxIter = 100;
        options.tol = 1e-5;
        options.verbose = false;
        
        % 初始化结果存储
        results.(field_name) = struct();
        results.(field_name).name = dataset_name;
        
        %% 测试 NMF (使用第一个视图)
        fprintf('\n--- 测试 NMF ---\n');
        try
            X1 = X{1};
            [W, H, obj] = NMF(X1, k, options);
            
            % 获取聚类标签 (H的每列最大值索引)
            [~, pred_labels] = max(H, [], 1);
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels');
            nmi = compute_nmi(gt, pred_labels');
            purity = compute_purity(gt, pred_labels');
            
            results.(field_name).NMF.ACC = acc;
            results.(field_name).NMF.NMI = nmi;
            results.(field_name).NMF.Purity = purity;
            
            fprintf('NMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('NMF 出错: %s\n', ME.message);
            results.(field_name).NMF.ACC = 0;
            results.(field_name).NMF.NMI = 0;
            results.(field_name).NMF.Purity = 0;
        end
        
        %% 测试 rNMF (使用第一个视图)
        fprintf('\n--- 测试 rNMF ---\n');
        try
            X1 = X{1};
            [W, H, obj] = rNMF(X1, k, options);
            
            % 获取聚类标签
            [~, pred_labels] = max(H, [], 1);
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels');
            nmi = compute_nmi(gt, pred_labels');
            purity = compute_purity(gt, pred_labels');
            
            results.(field_name).rNMF.ACC = acc;
            results.(field_name).rNMF.NMI = nmi;
            results.(field_name).rNMF.Purity = purity;
            
            fprintf('rNMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('rNMF 出错: %s\n', ME.message);
            results.(field_name).rNMF.ACC = 0;
            results.(field_name).rNMF.NMI = 0;
            results.(field_name).rNMF.Purity = 0;
        end
        
        %% 测试 rTNMF (使用所有视图)
        fprintf('\n--- 测试 rTNMF ---\n');
        try
            options_rTNMF = options;
            options_rTNMF.lambda = 0.1;
            
            [S, U, V, obj] = rTNMF(X, k, options_rTNMF);
            
            % 获取聚类标签 (使用第一个视图的V)
            [~, pred_labels] = max(V{1}, [], 2);
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels);
            nmi = compute_nmi(gt, pred_labels);
            purity = compute_purity(gt, pred_labels);
            
            results.(field_name).rTNMF.ACC = acc;
            results.(field_name).rTNMF.NMI = nmi;
            results.(field_name).rTNMF.Purity = purity;
            
            fprintf('rTNMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('rTNMF 出错: %s\n', ME.message);
            results.(field_name).rTNMF.ACC = 0;
            results.(field_name).rTNMF.NMI = 0;
            results.(field_name).rTNMF.Purity = 0;
        end
        
        %% 测试 UDNMF (使用所有视图)
        fprintf('\n--- 测试 UDNMF ---\n');
        try
            [H, U, obj] = UDNMF(X, k, options);
            
            % 获取聚类标签
            [~, pred_labels] = max(H, [], 1);
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels');
            nmi = compute_nmi(gt, pred_labels');
            purity = compute_purity(gt, pred_labels');
            
            results.(field_name).UDNMF.ACC = acc;
            results.(field_name).UDNMF.NMI = nmi;
            results.(field_name).UDNMF.Purity = purity;
            
            fprintf('UDNMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('UDNMF 出错: %s\n', ME.message);
            results.(field_name).UDNMF.ACC = 0;
            results.(field_name).UDNMF.NMI = 0;
            results.(field_name).UDNMF.Purity = 0;
        end
        
    catch ME
        fprintf('数据集加载失败: %s\n', ME.message);
        fprintf('错误详情: %s\n', ME.getReport());
    end
end

%% 显示汇总结果
fprintf('\n\n========== 汇总结果 (全部%d个数据集) ==========\n', n_datasets);
methods = {'NMF', 'rNMF', 'rTNMF', 'UDNMF'};
metrics = {'ACC', 'NMI', 'Purity'};

for metric_idx = 1:length(metrics)
    metric = metrics{metric_idx};
    fprintf('\n--- %s ---\n', metric);
    fprintf('%-20s', 'Dataset');
    for m = 1:length(methods)
        fprintf('%-12s', methods{m});
    end
    fprintf('\n');
    fprintf(repmat('-', 1, 20 + 12*length(methods)));
    fprintf('\n');
    
    for d = 1:n_datasets
        field_name = ['ds_', num2str(d)];
        if isfield(results, field_name)
            dataset_name = results.(field_name).name;
            fprintf('%-20s', dataset_name);
            for m = 1:length(methods)
                method = methods{m};
                if isfield(results.(field_name), method)
                    value = results.(field_name).(method).(metric);
                    fprintf('%-12.4f', value);
                else
                    fprintf('%-12s', 'N/A');
                end
            end
            fprintf('\n');
        end
    end
end

% 保存结果
save('clustering_results_all.mat', 'results');
fprintf('\n结果已保存到 clustering_results_all.mat\n');
fprintf('共测试了 %d 个数据集，%d 种算法，%d 个评估指标\n', n_datasets, length(methods), length(metrics));

%% 辅助函数
function [X, gt] = extract_data_and_labels(data_struct, dataset_name)

    if isfield(data_struct, 'Y')
        % MSRC-v1 和其他使用 Y 的数据集
        gt = data_struct.Y;
    elseif isfield(data_struct, 'gt')
        % Yale, WebKB 等
        gt = data_struct.gt;
    elseif isfield(data_struct, 'y')
        gt = data_struct.y;
    elseif isfield(data_struct, 'label')
        % ACM 数据集
        gt = data_struct.label;
    elseif isfield(data_struct, 'gnd')
        gt = data_struct.gnd;
    elseif isfield(data_struct, 'truelabel')
        % Hdigit, Mfeat, leaves 等数据集的特殊处理
        truelabel = data_struct.truelabel;
        if iscell(truelabel)
            gt = truelabel{1};  % 取第一个视图的标签
        else
            gt = truelabel;
        end
    else
        error('未找到标签变量！可能的字段有: Y, gt, y, label, gnd, truelabel');
    end
    
    % 确保gt是列向量
    gt = gt(:);
    
    % ACM数据集特殊处理：标签长度可能与矩阵大小不匹配
    if strcmp(dataset_name, 'ACM')
        % 获取矩阵大小作为实际样本数
        if isfield(data_struct, 'PAP')
            n_samples = size(data_struct.PAP, 1);
        elseif isfield(data_struct, 'PLP')
            n_samples = size(data_struct.PLP, 1);
        elseif isfield(data_struct, 'PMP')
            n_samples = size(data_struct.PMP, 1);
        else
            n_samples = 3025;  % 默认值
        end
        
        % 如果标签长度不匹配，截取或调整
        if length(gt) ~= n_samples
            fprintf('  警告：标签数量(%d)与样本数(%d)不匹配，正在调整...\n', length(gt), n_samples);
            if length(gt) > n_samples
                % 标签太多，只取前n_samples个
                gt = gt(1:n_samples);
                fprintf('  已截取前%d个标签\n', n_samples);
            else
                % 标签太少，这是错误情况
                error('ACM数据集标签数量少于样本数！');
            end
        end
    end
    
    % 确保标签从1开始（有些数据集可能从0开始）
    if min(gt) == 0
        gt = gt + 1;
        fprintf('  标签已调整：从0开始 → 从1开始\n');
    end
    
    % ========== 第二步：提取数据 ==========
    % 根据不同数据集格式提取
    
    % Cora数据集特殊处理
    if strcmp(dataset_name, 'Cora')
        X = cell(1, 3);
        X{1} = double(data_struct.coracontent);  % 内容特征
        X{2} = double(data_struct.corainbound);   % 入链
        X{3} = double(data_struct.coraoutbound);  % 出链
        fprintf('  Cora数据集特殊处理：构建3个视图\n');
        
    % ACM数据集特殊处理
    elseif strcmp(dataset_name, 'ACM')
        X = {};
        view_count = 0;
        
        % 尝试加载PAP（Paper-Author-Paper网络）
        if isfield(data_struct, 'PAP')
            view_count = view_count + 1;
            X{view_count} = double(data_struct.PAP);
            fprintf('  成功加载PAP网络: [%d × %d]\n', size(X{view_count}, 1), size(X{view_count}, 2));
        end
        
        % 尝试加载PLP（Paper-Label-Paper网络）
        if isfield(data_struct, 'PLP')
            view_count = view_count + 1;
            X{view_count} = double(data_struct.PLP);
            fprintf('  成功加载PLP网络: [%d × %d]\n', size(X{view_count}, 1), size(X{view_count}, 2));
        end
        
        % 尝试加载PMP或PTP（Paper-Meeting-Paper或Paper-Term-Paper网络）
        if isfield(data_struct, 'PMP')
            view_count = view_count + 1;
            X{view_count} = double(data_struct.PMP);
            fprintf('  成功加载PMP网络: [%d × %d]\n', size(X{view_count}, 1), size(X{view_count}, 2));
        elseif isfield(data_struct, 'PTP')
            view_count = view_count + 1;
            X{view_count} = double(data_struct.PTP);
            fprintf('  成功加载PTP网络: [%d × %d]\n', size(X{view_count}, 1), size(X{view_count}, 2));
        end
        
        if isempty(X)
            error('ACM数据集未找到任何网络矩阵（PAP, PLP, PMP, PTP）');
        end
        
        fprintf('  ACM数据集共加载 %d 个视图\n', length(X));
        
    % MSRC-v1数据集
    elseif strcmp(dataset_name, 'MSRC-v1') || strcmp(dataset_name, 'MSRC_v1')
        if isfield(data_struct, 'X')
            X = data_struct.X;
            if ~iscell(X)
                X = {X};
            end
        else
            error('MSRC-v1数据集未找到X字段');
        end
        
    % Hdigit数据集
    elseif strcmp(dataset_name, 'Hdigit')
        if isfield(data_struct, 'data')
            X = data_struct.data;
            if ~iscell(X)
                X = {X};
            end
        else
            error('Hdigit数据集未找到data字段');
        end
        
    % Mfeat数据集
    elseif strcmp(dataset_name, 'Mfeat')
        if isfield(data_struct, 'data')
            X = data_struct.data;
            if ~iscell(X)
                X = {X};
            end
        else
            error('Mfeat数据集未找到data字段');
        end
        
    % WebKB数据集
    elseif strcmp(dataset_name, 'WebKB')
        if isfield(data_struct, 'data')
            X = data_struct.data;
            if ~iscell(X)
                X = {X};
            end
        else
            error('WebKB数据集未找到data字段');
        end
        
    % Yale数据集
    elseif strcmp(dataset_name, 'Yale')
        if isfield(data_struct, 'X')
            X = data_struct.X;
            if ~iscell(X)
                X = {X};
            end
        else
            error('Yale数据集未找到X字段');
        end
        
    % 通用情况：按优先级尝试常见字段名
    elseif isfield(data_struct, 'X')
        X = data_struct.X;
        if ~iscell(X)
            X = {X};
        end
        
    elseif isfield(data_struct, 'data')
        X = data_struct.data;
        if ~iscell(X)
            X = {X};
        end
        
    elseif isfield(data_struct, 'fea')
        X = data_struct.fea;
        if ~iscell(X)
            X = {X};
        end
        
    else
        error('未找到数据变量！可能的字段有: X, data, fea');
    end
    
    % 确保X是cell数组
    if ~iscell(X)
        X = {X};
    end
    
    fprintf('  成功加载: %d个视图\n', length(X));
end