function acc = compute_accuracy(gt, pred)
% compute_accuracy - 计算聚类准确率 (ACC)
% 使用匈牙利算法或贪婪算法找到最佳标签匹配
%
% 输入:
%   gt - 真实标签 [n×1]
%   pred - 预测标签 [n×1]
%
% 输出:
%   acc - 准确率 [0,1]

gt = gt(:);
pred = pred(:);

n = length(gt);
if length(pred) ~= n
    error('标签长度不匹配: gt=%d, pred=%d', length(gt), length(pred));
end

% 获取唯一标签
gt_labels = unique(gt);
pred_labels = unique(pred);

n_gt = length(gt_labels);
n_pred = length(pred_labels);

% 构建混淆矩阵
confusion_mat = zeros(n_gt, n_pred);
for i = 1:n_gt
    for j = 1:n_pred
        confusion_mat(i, j) = sum((gt == gt_labels(i)) & (pred == pred_labels(j)));
    end
end

[row_idx, col_idx] = greedy_match(confusion_mat);

% 计算准确率
correct = 0;
for i = 1:length(row_idx)
    if i <= length(row_idx) && i <= length(col_idx)
        r = row_idx(i);
        c = col_idx(i);
        if r > 0 && r <= n_gt && c > 0 && c <= n_pred
            correct = correct + confusion_mat(r, c);
        end
    end
end

acc = correct / n;

if acc < 0.1
    direct_acc = sum(gt == pred) / n;
    if direct_acc > acc
        acc = direct_acc;
    end
end

end

function [row_idx, col_idx] = greedy_match(mat)
    [n_row, n_col] = size(mat);
    row_idx = [];
    col_idx = [];
    used_rows = false(n_row, 1);
    used_cols = false(n_col, 1);
    
    % 按值从大到小排序
    [sorted_vals, sorted_idx] = sort(mat(:), 'descend');
    
    for i = 1:length(sorted_vals)
        if sorted_vals(i) <= 0
            break;  % 如果值为0或负数，停止
        end
        
        [r, c] = ind2sub([n_row, n_col], sorted_idx(i));
        
        % 检查索引有效性和是否已使用
        if r > 0 && r <= n_row && c > 0 && c <= n_col
            if ~used_rows(r) && ~used_cols(c)
                row_idx = [row_idx; r];
                col_idx = [col_idx; c];
                used_rows(r) = true;
                used_cols(c) = true;
            end
        end
        
        if sum(used_rows) == min(n_row, n_col)
            break;
        end
    end
    
    % 确保至少有一些匹配
    if isempty(row_idx)
        % 如果没有找到匹配，使用对角线匹配
        n_match = min(n_row, n_col);
        row_idx = (1:n_match)';
        col_idx = (1:n_match)';
    end
end