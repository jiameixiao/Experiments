function nmi = compute_nmi(gt, pred)
% compute_nmi - 计算归一化互信息 (Normalized Mutual Information)
%
% 输入:
%   gt - 真实标签 [n×1]
%   pred - 预测标签 [n×1]
%
% 输出:
%   nmi - 归一化互信息 [0,1]

gt = gt(:);
pred = pred(:);

n = length(gt);
if length(pred) ~= n
    error('标签长度不匹配');
end

% 获取唯一标签
gt_labels = unique(gt);
pred_labels = unique(pred);

n_gt = length(gt_labels);
n_pred = length(pred_labels);

% 计算联合概率分布和边缘分布
joint_prob = zeros(n_gt, n_pred);
gt_prob = zeros(n_gt, 1);
pred_prob = zeros(n_pred, 1);

for i = 1:n_gt
    for j = 1:n_pred
        joint_prob(i, j) = sum((gt == gt_labels(i)) & (pred == pred_labels(j))) / n;
    end
    gt_prob(i) = sum(gt == gt_labels(i)) / n;
end

for j = 1:n_pred
    pred_prob(j) = sum(pred == pred_labels(j)) / n;
end

% 计算互信息 (Mutual Information)
mi = 0;
for i = 1:n_gt
    for j = 1:n_pred
        if joint_prob(i, j) > 0
            mi = mi + joint_prob(i, j) * log2(joint_prob(i, j) / (gt_prob(i) * pred_prob(j)));
        end
    end
end

% 计算熵
h_gt = 0;
for i = 1:n_gt
    if gt_prob(i) > 0
        h_gt = h_gt - gt_prob(i) * log2(gt_prob(i));
    end
end

h_pred = 0;
for j = 1:n_pred
    if pred_prob(j) > 0
        h_pred = h_pred - pred_prob(j) * log2(pred_prob(j));
    end
end

% 归一化互信息
if h_gt == 0 || h_pred == 0
    nmi = 0;
else
    % 使用算术平均
    nmi = 2 * mi / (h_gt + h_pred);
end

% 确保NMI在[0,1]范围内
nmi = max(0, min(1, nmi));

end