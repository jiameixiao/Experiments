function purity = compute_purity(gt, pred)
% compute_purity - 计算聚类纯度 (Purity)
%
% 输入:
%   gt - 真实标签 [n×1]
%   pred - 预测标签 [n×1]
%
% 输出:
%   purity - 纯度 [0,1]

gt = gt(:);
pred = pred(:);

n = length(gt);
if length(pred) ~= n
    error('标签长度不匹配');
end

% 获取唯一的预测标签
pred_labels = unique(pred);
n_clusters = length(pred_labels);

% 计算每个簇的纯度
total_correct = 0;

for i = 1:n_clusters
    % 获取当前簇的样本
    cluster_mask = (pred == pred_labels(i));
    cluster_gt = gt(cluster_mask);
    
    if ~isempty(cluster_gt)
        % 找到簇中最多的真实标签
        gt_labels_in_cluster = unique(cluster_gt);
        max_count = 0;
        
        for j = 1:length(gt_labels_in_cluster)
            count = sum(cluster_gt == gt_labels_in_cluster(j));
            if count > max_count
                max_count = count;
            end
        end
        
        total_correct = total_correct + max_count;
    end
end

% 计算纯度
purity = total_correct / n;

end