% process_and_export_data.m
% 一键处理原始数据并导出为 CSV 格式
%
% 输入: data/raw 下的原始 .mat 数据
% 输出: 
%   - data/interim/<dataset>_merged.mat
%   - data/interim/<dataset>_merged.csv
%
% 功能:
%   1. 将 lookLoca 和 lookValue 整合到 BHV_comp 表中
%   2. 添加计算字段 (chosen_path, optimal_path, is_optimal 等)
%   3. 导出为 CSV 格式

clear; clc;

%% 设置路径
script_dir = fileparts(mfilename('fullpath'));
project_root = fullfile(script_dir, '..', '..');
raw_data_dir = fullfile(project_root, 'data', 'raw');
interim_data_dir = fullfile(project_root, 'data', 'interim');
if ~isfolder(interim_data_dir)
    mkdir(interim_data_dir);
end
input_filename = 'eyeMovement_Xixi_5sessions.mat';
input_file = fullfile(raw_data_dir, input_filename);
[~, input_stem, ~] = fileparts(input_filename);

fprintf('==================================================\n');
fprintf('数据处理与导出工具\n');
fprintf('==================================================\n\n');

%% Step 1: 合并数据
fprintf('Step 1: 合并原始数据...\n');
BHV_merged = merge_raw_data(input_file);

%% Step 2: 导出为 CSV
fprintf('\nStep 2: 导出为 CSV 格式...\n');
output_csv = fullfile(interim_data_dir, [input_stem, '_merged.csv']);
export_to_csv(BHV_merged, output_csv);

%% 同时保存 .mat 文件
output_mat = fullfile(interim_data_dir, [input_stem, '_merged.mat']);
save(output_mat, 'BHV_merged', '-v7');
fprintf('  已保存: %s\n', output_mat);

%% 显示最终统计
fprintf('\n==================================================\n');
fprintf('处理完成\n');
fprintf('==================================================\n');
fprintf('输入文件: %s\n', input_file);
fprintf('输出文件:\n');
fprintf('  - %s\n', output_mat);
fprintf('  - %s\n', output_csv);
fprintf('\n数据统计:\n');
fprintf('  总 trial 数: %d\n', height(BHV_merged));
fprintf('  有效 trial: %d (%.1f%%)\n', ...
    sum(BHV_merged.trial_error == 0), 100*mean(BHV_merged.trial_error == 0));
fprintf('  选择最优路径: %d (%.1f%%)\n', ...
    sum(BHV_merged.is_optimal), 100*mean(BHV_merged.is_optimal));
fprintf('  平均探索长度: %.2f\n', mean(BHV_merged.exploration_length));


%% ========== 函数定义 ==========

function BHV_merged = merge_raw_data(input_file)
    % MERGE_RAW_DATA 合并原始数据到统一表格
    %
    % 输入: input_file - 原始 .mat 文件路径
    % 输出: BHV_merged - 整合后的表格
    
    fprintf('  加载原始数据: %s\n', input_file);
    load(input_file);
    
    n_trials = height(BHV_comp);
    fprintf('  BHV_comp: %d trials\n', n_trials);
    fprintf('  lookLoca: %d rows\n', size(lookLoca, 1));
    fprintf('  lookValue: %d rows\n', size(lookValue, 1));
    
    % 验证维度一致性
    if size(lookLoca, 1) ~= n_trials || size(lookValue, 1) ~= n_trials
        error('维度不一致: BHV_comp(%d), lookLoca(%d), lookValue(%d)', ...
            n_trials, size(lookLoca, 1), size(lookValue, 1));
    end
    
    % 将 lookLoca 转换为节点编号 (减去100)
    lookLoca_normalized = cell(n_trials, 1);
    for i = 1:n_trials
        raw_loca = lookLoca{i};
        if isempty(raw_loca)
            lookLoca_normalized{i} = [];
        else
            % 先过滤掉无效值 (>= 9000)，再减去 100
            valid_mask = raw_loca < 9000;
            if any(valid_mask)
                lookLoca_normalized{i} = raw_loca(valid_mask) - 100;
            else
                lookLoca_normalized{i} = [];
            end
        end
    end
    
    % 将 lookValue 转换为奖励值 (减去90)
    % 注意：需要与 lookLoca 的过滤同步
    lookValue_normalized = cell(n_trials, 1);
    for i = 1:n_trials
        raw_loca = lookLoca{i};
        raw_val = lookValue{i};
        if isempty(raw_loca) || isempty(raw_val)
            lookValue_normalized{i} = [];
        else
            % 使用与 lookLoca 相同的过滤条件
            valid_mask = raw_loca < 9000;
            if any(valid_mask)
                lookValue_normalized{i} = raw_val(valid_mask) - 90;
            else
                lookValue_normalized{i} = [];
            end
        end
    end
    
    % 提取 chosen_path
    chosen_path = cell(n_trials, 1);
    for i = 1:n_trials
        outcome_vec = BHV_comp.outcome{i};
        path_nodes = find(outcome_vec == 1)';
        if length(path_nodes) == 3
            chosen_path{i} = path_nodes;
        else
            chosen_path{i} = [];
        end
    end
    
    % 提取 optimal_path
    optimal_path = cell(n_trials, 1);
    for i = 1:n_trials
        best_vec = BHV_comp.best_path{i};
        path_nodes = find(best_vec == 1)';
        if length(path_nodes) == 3
            optimal_path{i} = path_nodes;
        else
            optimal_path{i} = [];
        end
    end
    
    % 计算探索序列长度
    exploration_length = zeros(n_trials, 1);
    for i = 1:n_trials
        exploration_length(i) = length(lookLoca_normalized{i});
    end
    
    % 计算所选路径总奖励
    chosen_path_reward = zeros(n_trials, 1);
    for i = 1:n_trials
        if ~isempty(chosen_path{i})
            chosen_path_reward(i) = sum(BHV_comp.sample{i}(chosen_path{i}));
        end
    end
    
    % 计算最优路径总奖励
    optimal_path_reward = zeros(n_trials, 1);
    for i = 1:n_trials
        if ~isempty(optimal_path{i})
            optimal_path_reward(i) = sum(BHV_comp.sample{i}(optimal_path{i}));
        end
    end
    
    % 判断是否选择了最优路径
    is_optimal = zeros(n_trials, 1);
    for i = 1:n_trials
        is_optimal(i) = isequal(chosen_path{i}, optimal_path{i});
    end
    
    % 构建整合后的表
    BHV_merged = BHV_comp;
    BHV_merged.lookLoca_raw = lookLoca;
    BHV_merged.lookLoca = lookLoca_normalized;
    BHV_merged.lookValue_raw = lookValue;
    BHV_merged.lookValue = lookValue_normalized;
    BHV_merged.chosen_path = chosen_path;
    BHV_merged.optimal_path = optimal_path;
    BHV_merged.exploration_length = exploration_length;
    BHV_merged.chosen_path_reward = chosen_path_reward;
    BHV_merged.optimal_path_reward = optimal_path_reward;
    BHV_merged.is_optimal = is_optimal;
    
    % 调整列顺序。不同原始数据版本不一定包含 day，因此只选择实际存在的列。
    preferred_columns = {...
        'day', 'trial_num', 'condition', 'trial_error', ...
        'sample', ...
        'lookLoca_raw', 'lookLoca', 'lookValue_raw', 'lookValue', 'exploration_length', ...
        'outcome', 'chosen_path', 'chosen_path_reward', ...
        'best_path', 'optimal_path', 'optimal_path_reward', 'is_optimal', ...
        'event_marker_time'};
    available_columns = preferred_columns(ismember(preferred_columns, BHV_merged.Properties.VariableNames));
    BHV_merged = BHV_merged(:, available_columns);
    
    fprintf('  合并完成: %d x %d\n', height(BHV_merged), width(BHV_merged));
end


function export_to_csv(BHV_merged, output_path)
    % EXPORT_TO_CSV 将表格导出为 CSV 格式
    %
    % 输入:
    %   BHV_merged - 整合后的表格
    %   output_path - CSV 输出路径
    
    fprintf('  转换数据为 CSV 格式...\n');
    
    col_names = BHV_merged.Properties.VariableNames;
    n_rows = height(BHV_merged);
    output_table = table();
    
    for c = 1:length(col_names)
        col_name = col_names{c};
        col_data = BHV_merged.(col_name);
        
        if strcmp(class(col_data), 'cell')
            % cell 数组转换为 JSON 字符串
            json_col = strings(n_rows, 1);
            for i = 1:n_rows
                cell_content = col_data{i};
                if isempty(cell_content)
                    json_col(i) = "[]";
                elseif isnumeric(cell_content)
                    if isrow(cell_content)
                        json_col(i) = jsonencode(cell_content);
                    else
                        json_col(i) = jsonencode(cell_content');
                    end
                else
                    json_col(i) = jsonencode(cell_content);
                end
            end
            output_table.(col_name) = json_col;
        elseif isnumeric(col_data)
            output_table.(col_name) = col_data;
        else
            output_table.(col_name) = string(col_data);
        end
    end
    
    writetable(output_table, output_path, 'Delimiter', ',');
    fprintf('  已保存: %s\n', output_path);
end
