function [Vr, U, V, obj, best_trial] = ECNMF_robust(X, k, options)

if nargin < 3
    options = struct();
end

if ~isfield(options, 'n_trials'), options.n_trials = 5; end

n_trials = options.n_trials;
verbose_orig = false;
if isfield(options, 'verbose')
    verbose_orig = options.verbose;
end

% 存储所有运行的结果
all_Vr = cell(n_trials, 1);
all_U = cell(n_trials, 1);
all_V = cell(n_trials, 1);
all_obj = cell(n_trials, 1);
final_obj = zeros(n_trials, 1);

% 多次运行
for trial = 1:n_trials
    % 设置不同的随机种子
    rng(trial * 42);
    
    % 单次运行时关闭详细输出
    options.verbose = false;
    
    try
        [Vr_trial, U_trial, V_trial, obj_trial] = ECNMF(X, k, options);
        
        all_Vr{trial} = Vr_trial;
        all_U{trial} = U_trial;
        all_V{trial} = V_trial;
        all_obj{trial} = obj_trial;
        final_obj(trial) = obj_trial(end);
        
        if verbose_orig
            fprintf('  Trial %d/%d: final_obj = %.4f\n', trial, n_trials, final_obj(trial));
        end
    catch ME
        if verbose_orig
            fprintf('  Trial %d/%d: 失败 - %s\n', trial, n_trials, ME.message);
        end
        final_obj(trial) = inf;
    end
end

% 选择目标函数最小的运行
[~, best_trial] = min(final_obj);

if final_obj(best_trial) < inf
    Vr = all_Vr{best_trial};
    U = all_U{best_trial};
    V = all_V{best_trial};
    obj = all_obj{best_trial};
    
    if verbose_orig
        fprintf('✓ 最佳运行: Trial %d, obj = %.4f\n', best_trial, final_obj(best_trial));
    end
else
    error('所有运行都失败了');
end

end