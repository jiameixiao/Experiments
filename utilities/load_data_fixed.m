function [X, labels, dataset_name] = load_data_fixed(filename)
    
    raw_data = load(filename);
    dataset_name = strrep(filename, '.mat', '');
    
    fprintf('Available fields in %s: ', filename);
    disp(fieldnames(raw_data));
    
    % 根据不同数据集的实际字段名进行处理
    if contains(filename, '3Sources')
        % 3Sources数据集 - 实际字段: X, gt
        if isfield(raw_data, 'X')
            if iscell(raw_data.X)
                X = cell(1, length(raw_data.X));
                for v = 1:length(raw_data.X)
                    X{v} = double(raw_data.X{v});
                end
            else
                X = {double(raw_data.X)};
            end
        else
            error('Cannot find X field in 3Sources dataset');
        end
        
        if isfield(raw_data, 'gt')
            labels = double(raw_data.gt);
        else
            error('Cannot find gt field in 3Sources dataset');
        end
        
    elseif contains(filename, 'leaves')
        % leaves数据集 - 实际字段: truelabel, data
        if isfield(raw_data, 'data')
            if iscell(raw_data.data)
                X = cell(1, length(raw_data.data));
                for v = 1:length(raw_data.data)
                    X{v} = double(raw_data.data{v})';
                end
            else
                X = {double(raw_data.data')};
            end
        else
            error('Cannot find data field in leaves dataset');
        end
        
        if isfield(raw_data, 'truelabel')
            if iscell(raw_data.truelabel)
                labels = double(raw_data.truelabel{1});
            else
                labels = double(raw_data.truelabel);
            end
        else
            error('Cannot find truelabel field in leaves dataset');
        end
        
        % ===== 立即对齐labels和data的样本数 =====
        n_samples_data = size(X{1}, 2);  % data的样本数（列数）
        n_labels = length(labels);
        
        if n_labels > n_samples_data
            fprintf('leaves dataset: truelabel has %d values but data has %d samples\n', ...
                n_labels, n_samples_data);
            fprintf('Truncating labels to match data samples\n');
            labels = labels(1:n_samples_data);
        end
        
        % ===== leaves数据集特殊处理2: 重映射标签到实际出现的类别 =====
        unique_labels_original = unique(labels);
        n_actual_classes = length(unique_labels_original);
        
        fprintf('leaves dataset: %d samples use %d different classes\n', ...
            length(labels), n_actual_classes);
        
        if n_actual_classes > n_samples_data
            fprintf('Too many classes (%d) for %d samples, keeping most frequent classes\n', ...
                n_actual_classes, n_samples_data);
            
            % 统计每个类别的样本数
            class_counts = zeros(n_actual_classes, 1);
            for i = 1:n_actual_classes
                class_counts(i) = sum(labels == unique_labels_original(i));
            end
            
            % 选择样本数最多的前k个类别
            [~, sorted_idx] = sort(class_counts, 'descend');
            k_keep = min(floor(n_samples_data * 0.8), n_actual_classes);
            classes_to_keep = unique_labels_original(sorted_idx(1:k_keep));
            
            mask = false(size(labels));
            for i = 1:length(classes_to_keep)
                mask = mask | (labels == classes_to_keep(i));
            end
            
            % 截断数据和标签
            for v = 1:length(X)
                X{v} = X{v}(:, mask);
            end
            labels = labels(mask);
            
            % 重映射标签为连续的1到k_keep
            unique_labels_original = classes_to_keep;
            n_actual_classes = k_keep;
        end
        
        % 重映射标签为连续的1到n_actual_classes
        labels_remapped = zeros(size(labels));
        for i = 1:n_actual_classes
            labels_remapped(labels == unique_labels_original(i)) = i;
        end
        labels = labels_remapped;
        
        fprintf('Final: %d samples, %d classes (remapped to [1, %d])\n', ...
            length(labels), n_actual_classes, n_actual_classes);
        
    elseif contains(filename, 'BBCSport')
        % BBCSport数据集 - 实际字段: X, gt
        if isfield(raw_data, 'X')
            if iscell(raw_data.X)
                X = cell(1, length(raw_data.X));
                for v = 1:length(raw_data.X)
                    X{v} = double(raw_data.X{v})';
                end
            else
                X = {double(raw_data.X')};
            end
        else
            error('Cannot find X field in BBCSport dataset');
        end
        
        if isfield(raw_data, 'gt')
            labels = double(raw_data.gt);
            
            % 对齐样本数
            min_samples = min([size(X{1}, 2), length(labels)]);
            for v = 1:length(X)
                if size(X{v}, 2) > min_samples
                    X{v} = X{v}(:, 1:min_samples);
                end
            end
            labels = labels(1:min_samples);
        else
            error('Cannot find gt field in BBCSport dataset');
        end
        
    elseif contains(filename, 'Citeseer')
        % Citeseer数据集 - 实际字段: X, y
        fprintf('Processing Citeseer dataset with optimized text data handling...\n');
        
        if isfield(raw_data, 'X')
            if iscell(raw_data.X)
                X = cell(1, length(raw_data.X));
                for v = 1:length(raw_data.X)
                    X_temp = double(raw_data.X{v})';
                    
                    % ===== TF-IDF归一化 =====
                    % 计算文档频率(DF)
                    doc_freq = sum(X_temp > 0, 2);
                    n_docs = size(X_temp, 2);
                    
                    % 计算IDF权重
                    idf = log((n_docs + 1) ./ (doc_freq + 1)) + 1;
                    
                    % 应用TF-IDF
                    X_temp = X_temp .* idf;
                    
                    % ===== L2归一化每个文档 =====
                    col_norms = sqrt(sum(X_temp.^2, 1));
                    col_norms(col_norms == 0) = 1;
                    X_temp = X_temp ./ col_norms;
                    
                    % ===== 特征选择 - 保留最有区分度的特征 =====
                    feature_variance = var(X_temp, 0, 2);
                    [~, top_features] = sort(feature_variance, 'descend');

                    n_features_keep = max(500, round(size(X_temp, 1) * 0.8));
                    n_features_keep = min(n_features_keep, size(X_temp, 1));
                    
                    X_temp = X_temp(top_features(1:n_features_keep), :);
                    
                    fprintf('  Reduced features from %d to %d\n', size(raw_data.X{v}, 1), n_features_keep);
                    
                    X{v} = X_temp;
                end
            else
                X_temp = double(raw_data.X')';
                
                % 应用相同的TF-IDF和归一化处理
                doc_freq = sum(X_temp > 0, 2);
                n_docs = size(X_temp, 2);
                idf = log((n_docs + 1) ./ (doc_freq + 1)) + 1;
                X_temp = X_temp .* idf;
                
                col_norms = sqrt(sum(X_temp.^2, 1));
                col_norms(col_norms == 0) = 1;
                X_temp = X_temp ./ col_norms;
                
                % 特征选择
                feature_variance = var(X_temp, 0, 2);
                [~, top_features] = sort(feature_variance, 'descend');
                n_features_keep = max(500, round(size(X_temp, 1) * 0.8));
                n_features_keep = min(n_features_keep, size(X_temp, 1));
                X_temp = X_temp(top_features(1:n_features_keep), :);
                
                X = {X_temp};
            end
        else
            error('Cannot find X field in Citeseer dataset');
        end
        
        if isfield(raw_data, 'y')
            labels = double(raw_data.y);
        else
            error('Cannot find y field in Citeseer dataset');
        end
        
        fprintf('Citeseer preprocessing complete: TF-IDF + L2 norm + feature selection\n');
        
    elseif contains(filename, 'Cora')
  
        fprintf('Processing Cora dataset with optimized text data handling...\n');
        
        content_field = '';
        if isfield(raw_data, 'coracontent')
            content_field = 'coracontent';
        elseif isfield(raw_data, 'conccontent')
            content_field = 'conccontent';
        elseif isfield(raw_data, 'content')
            content_field = 'content';
        else
           
            fields = fieldnames(raw_data);
            error('Cannot find content field in Cora dataset. Available fields: %s', strjoin(fields, ', '));
        end
        
        fprintf('Using field "%s" for Cora dataset\n', content_field);
        
        X_temp = double(raw_data.(content_field)')';
        
        % ===== Cora特殊优化1: TF-IDF归一化 =====
        % Cora是论文引用网络，特征是词频向量
        doc_freq = sum(X_temp > 0, 2);
        n_docs = size(X_temp, 2);
        
        % 计算IDF权重
        idf = log((n_docs + 1) ./ (doc_freq + 1)) + 1;
        
        % 应用TF-IDF
        X_temp = X_temp .* idf;
        
        % ===== Cora特殊优化2: L2归一化每个文档 =====
        col_norms = sqrt(sum(X_temp.^2, 1));
        col_norms(col_norms == 0) = 1;
        X_temp = X_temp ./ col_norms;
        
        % ===== Cora特殊优化3: 特征选择 - 保留最有区分度的特征 =====
        % 计算每个特征的方差，保留高方差特征
        feature_variance = var(X_temp, 0, 2);
        [~, top_features] = sort(feature_variance, 'descend');
        
        % Cora通常有1433个特征，保留前1000个或80%
        n_features_keep = max(1000, round(size(X_temp, 1) * 0.8));
        n_features_keep = min(n_features_keep, size(X_temp, 1));
        
        X_temp = X_temp(top_features(1:n_features_keep), :);
        
        fprintf('  Reduced features from %d to %d\n', size(raw_data.(content_field), 1), n_features_keep);
        
        % ===== 标准化缩放 =====
        % 对选择后的特征进行标准化
        feature_mean = mean(X_temp, 2);
        feature_std = std(X_temp, 0, 2);
        feature_std(feature_std == 0) = 1;
        X_temp = (X_temp - feature_mean) ./ feature_std;
        
        % 再次L2归一化
        col_norms = sqrt(sum(X_temp.^2, 1));
        col_norms(col_norms == 0) = 1;
        X_temp = X_temp ./ col_norms;
        
        X = {X_temp};
        
        fprintf('Cora preprocessing complete: TF-IDF + L2 norm + feature selection + standardization\n');
        
        if isfield(raw_data, 'y')
            labels = double(raw_data.y);
        else
            error('Cannot find y field in Cora dataset');
        end
        
    elseif contains(filename, 'ORL')
        % ORL数据集 - 实际字段: gt, X
        fprintf('Processing ORL dataset...\n');
        
        if isfield(raw_data, 'X')
            if iscell(raw_data.X)
                X = cell(1, length(raw_data.X));
                for v = 1:length(raw_data.X)
                    X{v} = double(raw_data.X{v})';
                end
            else
                X = {double(raw_data.X')};
            end
        else
            error('Cannot find X field in ORL dataset');
        end
        
        if isfield(raw_data, 'gt')
            labels = double(raw_data.gt);
        else
            error('Cannot find gt field in ORL dataset');
        end
        
        % ===== ORL数据集特殊处理 =====
        % 首先对齐所有视图到相同样本数
        n_samples_list = zeros(1, length(X));
        for v = 1:length(X)
            n_samples_list(v) = size(X{v}, 2);
        end
        min_samples = min(n_samples_list);
        
        fprintf('ORL dataset: Aligning all views to %d samples\n', min_samples);
        
        % 截断所有视图
        for v = 1:length(X)
            if size(X{v}, 2) > min_samples
                X{v} = X{v}(:, 1:min_samples);
            end
        end
        
        % ===== 关键: 同时截断标签到相同长度 =====
        if length(labels) > min_samples
            fprintf('Truncating labels from %d to %d\n', length(labels), min_samples);
            labels = labels(1:min_samples);
        elseif length(labels) < min_samples
            fprintf('Warning: Labels (%d) shorter than data (%d). Truncating data.\n', ...
                length(labels), min_samples);
            min_samples = length(labels);
            for v = 1:length(X)
                X{v} = X{v}(:, 1:min_samples);
            end
        end
        
        fprintf('Applying ORL-specific data enhancement...\n');
        
        for v = 1:length(X)
            
            feature_mean = mean(X{v}, 2);
            X{v} = X{v} - feature_mean;

            feature_variance = var(X{v}, 0, 2);
            [~, feature_rank] = sort(feature_variance, 'descend');

            n_total_features = size(X{v}, 1);
            n_keep = min(round(n_total_features * 0.5), 2000);
            n_keep = max(n_keep, 500); 
            
            if n_keep < n_total_features
                X{v} = X{v}(feature_rank(1:n_keep), :);
                fprintf('  View %d: Selected top %d/%d features (%.1f%%)\n', ...
                    v, n_keep, n_total_features, 100*n_keep/n_total_features);
            end

            sample_norms = sqrt(sum(X{v}.^2, 1));
            sample_norms(sample_norms == 0) = 1;
            X{v} = X{v} ./ sample_norms;
            
            % 特征级标准化
            feature_std = std(X{v}, 0, 2);
            feature_std(feature_std == 0) = 1;
            X{v} = X{v} ./ feature_std;
        end
        
        % 视图间特征对齐（确保所有视图有相同维度）
        min_feature_dim = min(cellfun(@(x) size(x, 1), X));
        for v = 1:length(X)
            if size(X{v}, 1) > min_feature_dim
                % 选择方差最大的特征来匹配最小维度
                feature_var = var(X{v}, 0, 2);
                [~, idx] = sort(feature_var, 'descend');
                X{v} = X{v}(idx(1:min_feature_dim), :);
                fprintf('  View %d aligned to %d features\n', v, min_feature_dim);
            end
        end
        
        fprintf('ORL data enhancement complete. Final feature dimension: %d\n', min_feature_dim);
        
    elseif contains(filename, 'Hdigit')
        % Hdigit数据集 - 字段: data, truelabel
        fprintf('Processing Hdigit dataset...\n');
        
        if isfield(raw_data, 'data')
            if iscell(raw_data.data)
                X = cell(1, length(raw_data.data));
                for v = 1:length(raw_data.data)
                    X{v} = double(raw_data.data{v});
                    fprintf('  View %d: %d features x %d samples\n', v, size(X{v}, 1), size(X{v}, 2));
                end
            else
                X = {double(raw_data.data)};
            end
        else
            error('Cannot find data field in Hdigit dataset');
        end
        
        if isfield(raw_data, 'truelabel')
            if iscell(raw_data.truelabel)
                labels = double(raw_data.truelabel{1});
                if size(labels, 1) == 1
                    labels = labels';
                end
            else
                labels = double(raw_data.truelabel);
            end
        else
            error('Cannot find truelabel field in Hdigit dataset');
        end
        
    elseif contains(filename, 'Mfeat')
        % Mfeat数据集 - 字段: data, truelabel
        fprintf('Processing Mfeat dataset...\n');
        
        if isfield(raw_data, 'data')
            if iscell(raw_data.data)
                X = cell(1, length(raw_data.data));
                for v = 1:length(raw_data.data)
                    X{v} = double(raw_data.data{v});
                    fprintf('  View %d: %d features x %d samples\n', v, size(X{v}, 1), size(X{v}, 2));
                end
            else
                X = {double(raw_data.data)};
            end
        else
            error('Cannot find data field in Mfeat dataset');
        end
        
        if isfield(raw_data, 'truelabel')
            if iscell(raw_data.truelabel)
                labels = double(raw_data.truelabel{1});
                if size(labels, 2) == 1
                    % 已经是列向量
                else
                    labels = labels';
                end
            else
                labels = double(raw_data.truelabel);
            end
        else
            error('Cannot find truelabel field in Mfeat dataset');
        end
        
    elseif contains(filename, 'WebKB')
        % WebKB数据集 - 字段: data, gt (或 truelabel)
        fprintf('Processing WebKB dataset...\n');
        
        if isfield(raw_data, 'data')
            if iscell(raw_data.data)
                X = cell(1, length(raw_data.data));
                for v = 1:length(raw_data.data)
                    X{v} = double(raw_data.data{v});
                    fprintf('  View %d: %d features x %d samples\n', v, size(X{v}, 1), size(X{v}, 2));
                end
            else
                X = {double(raw_data.data)};
            end
        else
            error('Cannot find data field in WebKB dataset');
        end
        
        if isfield(raw_data, 'gt')
            labels = double(raw_data.gt);
        elseif isfield(raw_data, 'truelabel')
            if iscell(raw_data.truelabel)
                labels = double(raw_data.truelabel{1});
            else
                labels = double(raw_data.truelabel);
            end
        else
            error('Cannot find gt or truelabel field in WebKB dataset');
        end
        
        if size(labels, 2) > 1
            labels = labels';
        end
        
    elseif contains(filename, 'Yale')
        % Yale数据集 - 字段: X, gt
        fprintf('Processing Yale dataset...\n');
        
        if isfield(raw_data, 'X')
            if iscell(raw_data.X)
                X = cell(1, length(raw_data.X));
                for v = 1:length(raw_data.X)
                    X{v} = double(raw_data.X{v});
                    fprintf('  View %d: %d features x %d samples\n', v, size(X{v}, 1), size(X{v}, 2));
                end
            else
                X = {double(raw_data.X)};
            end
        else
            error('Cannot find X field in Yale dataset');
        end
        
        if isfield(raw_data, 'gt')
            labels = double(raw_data.gt);
        else
            error('Cannot find gt field in Yale dataset');
        end
        
        if size(labels, 2) > 1
            labels = labels';
        end
        
    elseif contains(filename, 'ACM')
        % ACM数据集 - 字段: PAP, PLP, PMP, PTP, feature, label
        fprintf('Processing ACM dataset...\n');
        
        X = cell(1, 5);
        
        if isfield(raw_data, 'PAP')
            X{1} = double(raw_data.PAP);
            fprintf('  View 1 (PAP): %d x %d\n', size(X{1}, 1), size(X{1}, 2));
        end
        
        if isfield(raw_data, 'PLP')
            X{2} = double(raw_data.PLP);
            fprintf('  View 2 (PLP): %d x %d\n', size(X{2}, 1), size(X{2}, 2));
        end
        
        if isfield(raw_data, 'PMP')
            X{3} = double(raw_data.PMP);
            fprintf('  View 3 (PMP): %d x %d\n', size(X{3}, 1), size(X{3}, 2));
        end
        
        if isfield(raw_data, 'PTP')
            X{4} = double(raw_data.PTP);
            fprintf('  View 4 (PTP): %d x %d\n', size(X{4}, 1), size(X{4}, 2));
        end
        
        if isfield(raw_data, 'feature')
            X{5} = double(raw_data.feature)';
            fprintf('  View 5 (feature): %d x %d\n', size(X{5}, 1), size(X{5}, 2));
        end
        
        if isfield(raw_data, 'label')
            labels_raw = raw_data.label;
            if size(labels_raw, 2) == 3
                [~, labels] = max(labels_raw, [], 2);
                labels = double(labels);
            else
                labels = double(labels_raw);
            end
        else
            error('Cannot find label field in ACM dataset');
        end
        
        fprintf('ACM dataset: %d samples, %d classes\n', length(labels), length(unique(labels)));
        
    else
        error('Unknown dataset format: %s', filename);
    end
    
    skip_general_preprocessing = contains(filename, 'Citeseer') || contains(filename, 'Cora') || contains(filename, 'ORL');
    
    if ~skip_general_preprocessing
        for v = 1:length(X)
            % 检查并处理NaN和Inf
            X{v}(isnan(X{v})) = 0;
            X{v}(isinf(X{v})) = 0;
            
            % 如果有负值,先平移到非负
            min_val = min(X{v}(:));
            if min_val < 0
                X{v} = X{v} - min_val;
            end
            
            % 最小-最大归一化
            min_val = min(X{v}(:));
            max_val = max(X{v}(:));
            if max_val > min_val
                X{v} = (X{v} - min_val) / (max_val - min_val);
            else
                X{v} = zeros(size(X{v}));
            end
            
            % 添加小的噪声避免完全相同的特征
            X{v} = X{v} + randn(size(X{v})) * 1e-6;
        end
    else
        % 对于Citeseer、Cora和ORL，只做基本的NaN/Inf清理
        for v = 1:length(X)
            X{v}(isnan(X{v})) = 0;
            X{v}(isinf(X{v})) = 0;
            % 添加更小的噪声以保持数据分布
            X{v} = X{v} + randn(size(X{v})) * 1e-8;
        end
        if contains(filename, 'ORL')
            fprintf('Skipped general min-max normalization for ORL dataset (already enhanced)\n');
        else
            fprintf('Skipped general min-max normalization for text dataset\n');
        end
    end
    
    % 确保标签是列向量
    if size(labels, 2) > 1
        labels = labels';
    end

    unique_labels = unique(labels);
    n_unique = length(unique_labels);
    
    fprintf('Original labels: %d unique values\n', n_unique);
    
    % 创建新的连续标签（从1到n_unique）
    labels_new = zeros(size(labels));
    for i = 1:n_unique
        labels_new(labels == unique_labels(i)) = i;
    end
    labels = labels_new;
    
    % 验证标签范围
    min_label = min(labels);
    max_label = max(labels);
    
    if min_label < 1 || max_label > n_unique
        fprintf('Warning: Label range [%d, %d] is invalid. Fixing...\n', min_label, max_label);
        % 强制修复
        labels(labels < 1) = 1;
        labels(labels > n_unique) = n_unique;
    end
    
    fprintf('Remapped labels to range [%d, %d]\n', min(labels), max(labels));
    
    % 确保所有视图有相同的样本数
    n_samples = size(X{1}, 2);
    for v = 2:length(X)
        if size(X{v}, 2) ~= n_samples
            fprintf('Warning: View %d has %d samples, view 1 has %d samples. Aligning to minimum.\n', ...
                v, size(X{v}, 2), n_samples);
            min_samples = min(n_samples, size(X{v}, 2));
            for vv = 1:length(X)
                if size(X{vv}, 2) > min_samples
                    X{vv} = X{vv}(:, 1:min_samples);
                end
            end
            if length(labels) > min_samples
                labels = labels(1:min_samples);
            end
            n_samples = min_samples;
            break;
        end
    end
    
    fprintf('Successfully loaded %s: %d views, %d samples, %d classes\n', ...
        filename, length(X), size(X{1}, 2), length(unique(labels)));
end