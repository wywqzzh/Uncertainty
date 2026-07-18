% merge_mask_data.m
% 将 data/raw/mask 下的三个探索数据文件合并为 data/raw/Yaya_mask.mat
%
% 处理规则:
%   - BHV_comp: 纵向拼接
%   - lookLoca: 纵向拼接
%   - lookValue: 纵向拼接
% 保存格式:
%   - 保持为 MATLAB v7.3
%   - 变量名保持不变: BHV_comp, lookLoca, lookValue

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
project_root = fullfile(script_dir, '..', '..');
input_dir = fullfile(project_root, 'data', 'raw', 'mask');
output_dir = fullfile(project_root, 'data', 'raw');

input_files = {
    fullfile(input_dir, 'explorationEyeTrack_Yaya_260331.mat')
    fullfile(input_dir, 'explorationEyeTrack_Yaya_260401.mat')
    fullfile(input_dir, 'explorationEyeTrack_Yaya_260402.mat')
};

output_file = fullfile(output_dir, 'Yaya_mask.mat');

fprintf('==================================================\n');
fprintf('Mask 数据合并\n');
fprintf('==================================================\n\n');

BHV_comp = [];
lookLoca = {};
lookValue = {};

for i = 1:numel(input_files)
    file_path = input_files{i};
    if ~isfile(file_path)
        error('找不到输入文件: %s', file_path);
    end

    S = load(file_path, 'BHV_comp', 'lookLoca', 'lookValue');
    if ~isfield(S, 'BHV_comp') || ~isfield(S, 'lookLoca') || ~isfield(S, 'lookValue')
        error('文件缺少所需变量: %s', file_path);
    end

    if i == 1
        BHV_comp = S.BHV_comp;
        lookLoca = S.lookLoca;
        lookValue = S.lookValue;
    else
        BHV_comp = [BHV_comp; S.BHV_comp];
        lookLoca = [lookLoca; S.lookLoca];
        lookValue = [lookValue; S.lookValue];
    end
end

save(output_file, 'BHV_comp', 'lookLoca', 'lookValue', '-v7.3');

fprintf('合并完成\n');
fprintf('输出文件: %s\n', output_file);
fprintf('BHV_comp: %d x %d\n', height(BHV_comp), width(BHV_comp));
fprintf('lookLoca: %d x %d\n', size(lookLoca, 1), size(lookLoca, 2));
fprintf('lookValue: %d x %d\n', size(lookValue, 1), size(lookValue, 2));
