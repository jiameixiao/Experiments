clear; clc;

rng(2024);
fprintf('Random seed set to 2024 for reproducibility\n\n');

% ===== 数据集列表（12个）=====
datasets = {
    'dataset_3Sources', 'leaves', 'BBCSport', 'Citeseer', 'Cora', 'ORL', ...
    'Hdigit', 'Mfeat', 'MSRC-v1', 'WebKB', 'Yale', 'ACM'
};
n_datasets = length(datasets);

fprintf('总共将测试 %d 个数据集\n', n_datasets);
fprintf('原始数据集: dataset_3Sources, leaves, BBCSport, Citeseer, Cora, ORL\n');
fprintf('新增数据集: Hdigit, Mfeat, MSRC-v1, WebKB, Yale, ACM\n\n');

% 存储结果
results = struct();

% 对每个数据集进行测试
for d = 1:n_datasets
    dataset_name = datasets{d};
    field_name = ['ds_', num2str(d)];
    
    fprintf('\n========== 处理数据集 %d/%d: %s ==========\n', d, n_datasets, dataset_name);
    
    try
        % 加载数据
        data_struct = load([dataset_name, '.mat']);
        
        % 提取数据和标签
        [X, gt] = extract_data_and_labels(data_struct, dataset_name);
        
        % 确保X中每个视图的维度是 [特征数 × 样本数]
        n_samples = length(gt);
        for v = 1:length(X)
            [dim1, dim2] = size(X{v});
            if dim2 == n_samples
                % 维度正确
            elseif dim1 == n_samples
                X{v} = X{v}';
                fprintf('  视图%d已转置: [%d × %d]\n', v, size(X{v}, 1), size(X{v}, 2));
            else
                warning('视图%d维度不匹配样本数！', v);
            end
            
            % 转换为double类型
            X{v} = double(X{v});
            
            % NMF要求数据非负，进行预处理
            if any(X{v}(:) < 0)
                fprintf('  视图%d包含负值，进行归一化...\n', v);
                X{v} = X{v} - min(X{v}(:));
            end
            
            % 归一化到 [0, 1]
            max_val = max(X{v}(:));
            if max_val > 0
                X{v} = X{v} / max_val;
            end
            
            % 避免全零数据
            X{v} = X{v} + eps;
        end
        
        % 确保gt是列向量
        gt = gt(:);
        
        % 确保标签从1开始
        if min(gt) == 0
            gt = gt + 1;
            fprintf('  标签已调整：从0开始 -> 从1开始\n');
        end
        
        % 确定聚类数
        k = length(unique(gt));
        fprintf('样本数: %d, 视图数: %d, 聚类数: %d\n', n_samples, length(X), k);
        
        % 显示每个视图的大小
        for v = 1:length(X)
            fprintf('  视图%d: [%d × %d]\n', v, size(X{v}, 1), size(X{v}, 2));
        end
        
        % 设置参数
        options.maxIter = 200;
        options.tol = 1e-5;
        options.verbose = false;
        
        % 初始化结果存储
        results.(field_name) = struct();
        results.(field_name).name = dataset_name;
        
        %% 测试 MultiNMF
        fprintf('\n--- 测试 MultiNMF ---\n');
        try
            [H, U, obj] = MultiNMF(X, k, options);
            
            fprintf('  H矩阵大小: %s\n', mat2str(size(H)));
            
            % 获取聚类标签
            [max_vals, pred_labels] = max(H, [], 1);
            pred_labels = pred_labels(:);
            
            fprintf('  预测标签唯一值: %s\n', mat2str(unique(pred_labels)'));
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels);
            nmi = compute_nmi(gt, pred_labels);
            purity = compute_purity(gt, pred_labels);
            
            results.(field_name).MultiNMF.ACC = acc;
            results.(field_name).MultiNMF.NMI = nmi;
            results.(field_name).MultiNMF.Purity = purity;
            
            fprintf('MultiNMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('MultiNMF 出错: %s\n', ME.message);
            results.(field_name).MultiNMF.ACC = 0;
            results.(field_name).MultiNMF.NMI = 0;
            results.(field_name).MultiNMF.Purity = 0;
        end
        
        %% 测试 DMF_MVC
        fprintf('\n--- 测试 DMF_MVC ---\n');
        try
            options_dmf = options;
            options_dmf.lambda = 0.1;
            
            [H, U, V, obj] = DMF_MVC(X, k, options_dmf);
            
            fprintf('  H矩阵大小: %s\n', mat2str(size(H)));
            
            % 获取聚类标签
            [max_vals, pred_labels] = max(H, [], 1);
            pred_labels = pred_labels(:);
            
            fprintf('  预测标签唯一值: %s\n', mat2str(unique(pred_labels)'));
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels);
            nmi = compute_nmi(gt, pred_labels);
            purity = compute_purity(gt, pred_labels);
            
            results.(field_name).DMF_MVC.ACC = acc;
            results.(field_name).DMF_MVC.NMI = nmi;
            results.(field_name).DMF_MVC.Purity = purity;
            
            fprintf('DMF_MVC - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('DMF_MVC 出错: %s\n', ME.message);
            results.(field_name).DMF_MVC.ACC = 0;
            results.(field_name).DMF_MVC.NMI = 0;
            results.(field_name).DMF_MVC.Purity = 0;
        end
        
        %% 测试 LP_DiNMF
        fprintf('\n--- 测试 LP_DiNMF ---\n');
        try
            options_lp = options;
            options_lp.lambda = 0.01;
            options_lp.k_nn = 5;
            
            [H, W, obj] = LP_DiNMF(X, k, options_lp);
            
            fprintf('  H矩阵大小: %s\n', mat2str(size(H)));
            
            % 获取聚类标签
            [max_vals, pred_labels] = max(H, [], 1);
            pred_labels = pred_labels(:);
            
            fprintf('  预测标签唯一值: %s\n', mat2str(unique(pred_labels)'));
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels);
            nmi = compute_nmi(gt, pred_labels);
            purity = compute_purity(gt, pred_labels);
            
            results.(field_name).LP_DiNMF.ACC = acc;
            results.(field_name).LP_DiNMF.NMI = nmi;
            results.(field_name).LP_DiNMF.Purity = purity;
            
            fprintf('LP_DiNMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('LP_DiNMF 出错: %s\n', ME.message);
            results.(field_name).LP_DiNMF.ACC = 0;
            results.(field_name).LP_DiNMF.NMI = 0;
            results.(field_name).LP_DiNMF.Purity = 0;
        end
        
        %% 测试 ECNMF
        fprintf('\n--- 测试 ECNMF ---\n');
        try
            options_ec = options;
            options_ec.lambda = 0.1;
            options_ec.gamma = 0.1;
            options_ec.n_trials = 5;
            options_ec.verbose = true;
            
            fprintf('  使用多次运行策略优化结果 (n_trials=%d)...\n', options_ec.n_trials);
            [Vr, U, V, obj, best_trial] = ECNMF_robust(X, k, options_ec);
            
            fprintf('  Vr矩阵大小: %s (最佳: Trial %d)\n', ...
                    mat2str(size(Vr)), best_trial);
            
            % 获取聚类标签
            [max_vals, pred_labels] = max(Vr, [], 1);
            pred_labels = pred_labels(:);
            
            fprintf('  预测标签唯一值: %s\n', mat2str(unique(pred_labels)'));
            
            % 计算指标
            acc = compute_accuracy(gt, pred_labels);
            nmi = compute_nmi(gt, pred_labels);
            purity = compute_purity(gt, pred_labels);
            
            results.(field_name).ECNMF.ACC = acc;
            results.(field_name).ECNMF.NMI = nmi;
            results.(field_name).ECNMF.Purity = purity;
            
            fprintf('ECNMF - ACC: %.4f, NMI: %.4f, Purity: %.4f\n', acc, nmi, purity);
        catch ME
            fprintf('ECNMF 出错: %s\n', ME.message);
            fprintf('错误详情: %s\n', ME.getReport());
            results.(field_name).ECNMF.ACC = 0;
            results.(field_name).ECNMF.NMI = 0;
            results.(field_name).ECNMF.Purity = 0;
        end
        
    catch ME
        fprintf('❌ 数据集 %s 加载或处理失败: %s\n', dataset_name, ME.message);
        fprintf('错误详情:\n%s\n', ME.getReport());
        
        % 即使失败也记录该数据集（标记为失败）
        results.(field_name) = struct();
        results.(field_name).name = dataset_name;
        results.(field_name).error = ME.message;
    end
end

%% 显示汇总结果
fprintf('\n\n========== 汇总结果 (所有12个数据集) ==========\n');
methods = {'MultiNMF', 'DMF_MVC', 'LP_DiNMF', 'ECNMF'};
metrics = {'ACC', 'NMI', 'Purity'};

for metric_idx = 1:length(metrics)
    metric = metrics{metric_idx};
    fprintf('\n--- %s ---\n', metric);
    fprintf('%-25s', 'Dataset');
    for m = 1:length(methods)
        fprintf('%-15s', methods{m});
    end
    fprintf('\n');
    fprintf(repmat('-', 1, 25 + 15*length(methods)));
    fprintf('\n');
    
    for d = 1:n_datasets
        field_name = ['ds_', num2str(d)];
        if isfield(results, field_name)
            dataset_name = results.(field_name).name;
            fprintf('%-25s', dataset_name);
            
            for m = 1:length(methods)
                method = methods{m};
                if isfield(results.(field_name), method) && isfield(results.(field_name).(method), metric)
                    value = results.(field_name).(method).(metric);
                    fprintf('%-15.4f', value);
                else
                    fprintf('%-15s', 'N/A');
                end
            end
            fprintf('\n');
        end
    end
end


% 保存结果
save('all_datasets_results.mat', 'results');
fprintf('\n✓ 结果已保存到 all_datasets_results.mat\n');

%% ==================== 辅助函数 ====================
function [X, gt] = extract_data_and_labels(data_struct, dataset_name)
    %% 特殊处理：Hdigit
    if strcmp(dataset_name, 'Hdigit')
        fprintf('  [特殊处理] Hdigit数据集\n');
        
        if isfield(data_struct, 'data')
            X = data_struct.data;
            if ~iscell(X), X = {X}; end
        else
            error('Hdigit: 未找到data字段');
        end
        
        if isfield(data_struct, 'truelabel')
            truelabel = data_struct.truelabel;
            if iscell(truelabel)
                gt = truelabel{1};
            else
                gt = truelabel;
            end
        else
            error('Hdigit: 未找到truelabel字段');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 特殊处理：Mfeat
    if strcmp(dataset_name, 'Mfeat')
        fprintf('  [特殊处理] Mfeat数据集\n');
        
        if isfield(data_struct, 'data')
            X = data_struct.data;
            if ~iscell(X), X = {X}; end
        else
            error('Mfeat: 未找到data字段');
        end
        
        if isfield(data_struct, 'truelabel')
            truelabel = data_struct.truelabel;
            if iscell(truelabel)
                gt = truelabel{1};
            else
                gt = truelabel;
            end
        else
            error('Mfeat: 未找到truelabel字段');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 特殊处理：MSRC-v1
    if strcmp(dataset_name, 'MSRC-v1')
        fprintf('  [特殊处理] MSRC-v1数据集\n');
        
        if isfield(data_struct, 'X')
            X = data_struct.X;
            if ~iscell(X), X = {X}; end
        else
            error('MSRC-v1: 未找到X字段');
        end
        
        if isfield(data_struct, 'Y')
            gt = data_struct.Y;
        else
            error('MSRC-v1: 未找到Y字段');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 特殊处理：WebKB
    if strcmp(dataset_name, 'WebKB')
        fprintf('  [特殊处理] WebKB数据集\n');
        
        if isfield(data_struct, 'data')
            X = data_struct.data;
            if ~iscell(X), X = {X}; end
        else
            error('WebKB: 未找到data字段');
        end
        
        if isfield(data_struct, 'gt')
            gt = data_struct.gt;
        elseif isfield(data_struct, 'truelabel')
            truelabel = data_struct.truelabel;
            if iscell(truelabel)
                gt = truelabel{1};
            else
                gt = truelabel;
            end
        else
            error('WebKB: 未找到标签字段');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 特殊处理：Yale
    if strcmp(dataset_name, 'Yale')
        fprintf('  [特殊处理] Yale数据集\n');
        
        if isfield(data_struct, 'X')
            X = data_struct.X;
            if ~iscell(X), X = {X}; end
        else
            error('Yale: 未找到X字段');
        end
        
        if isfield(data_struct, 'gt')
            gt = data_struct.gt;
        else
            error('Yale: 未找到gt字段');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 特殊处理：ACM
    if strcmp(dataset_name, 'ACM')
        fprintf('  [特殊处理] ACM数据集\n');
        
        X = {};
        
        if isfield(data_struct, 'PAP')
            X{end+1} = double(data_struct.PAP);
            fprintf('    添加视图: PAP\n');
        end
        
        if isfield(data_struct, 'PLP')
            X{end+1} = double(data_struct.PLP);
            fprintf('    添加视图: PLP\n');
        end
        
        if isfield(data_struct, 'PMP')
            X{end+1} = double(data_struct.PMP);
            fprintf('    添加视图: PMP\n');
        end
        
        if isfield(data_struct, 'PTP')
            X{end+1} = double(data_struct.PTP);
            fprintf('    添加视图: PTP\n');
        end
        
        if isfield(data_struct, 'feature')
            X{end+1} = double(data_struct.feature);
            fprintf('    添加视图: feature\n');
        end
        
        if isempty(X)
            error('ACM: 未找到任何视图数据');
        end
        
        if isfield(data_struct, 'label')
            label = data_struct.label;
            if size(label, 2) > 1
                [~, gt] = max(label, [], 2);
            else
                gt = label;
            end
        else
            error('ACM: 未找到label字段');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 特殊处理：Cora（来自原始代码）
    if strcmp(dataset_name, 'Cora')
        fprintf('  [特殊处理] Cora数据集\n');
        
        X = cell(1, 3);
        X{1} = double(data_struct.coracontent);
        X{2} = double(data_struct.corainbound);
        X{3} = double(data_struct.coraoutbound);
        
        % 提取标签
        if isfield(data_struct, 'gt')
            gt = data_struct.gt;
        elseif isfield(data_struct, 'y')
            gt = data_struct.y;
        elseif isfield(data_struct, 'Y')
            gt = data_struct.Y;
        elseif isfield(data_struct, 'label')
            gt = data_struct.label;
        elseif isfield(data_struct, 'gnd')
            gt = data_struct.gnd;
        else
            error('Cora: 未找到标签变量');
        end
        
        gt = gt(:);
        return;
    end
    
    %% 通用处理（适用于其他数据集）
    fprintf('  [通用处理] %s数据集\n', dataset_name);
    
    % 提取标签
    if isfield(data_struct, 'gt')
        gt = data_struct.gt;
    elseif isfield(data_struct, 'y')
        gt = data_struct.y;
    elseif isfield(data_struct, 'Y')
        gt = data_struct.Y;
    elseif isfield(data_struct, 'label')
        gt = data_struct.label;
    elseif isfield(data_struct, 'gnd')
        gt = data_struct.gnd;
    elseif isfield(data_struct, 'truelabel')
        truelabel = data_struct.truelabel;
        if iscell(truelabel)
            gt = truelabel{1};
        else
            gt = truelabel;
        end
    else
        error('%s: 未找到标签变量', dataset_name);
    end
    
    gt = gt(:);
    
    % 提取数据
    if isfield(data_struct, 'X')
        X = data_struct.X;
        if ~iscell(X), X = {X}; end
    elseif isfield(data_struct, 'data')
        X = data_struct.data;
        if ~iscell(X), X = {X}; end
    elseif isfield(data_struct, 'fea')
        X = data_struct.fea;
        if ~iscell(X), X = {X}; end
    else
        error('%s: 未找到数据变量', dataset_name);
    end
end