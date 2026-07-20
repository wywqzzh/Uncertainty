% merge_xixi_new_data.m
% Merge the Xixi_new session files while preserving trial-level alignment.

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
project_root = fullfile(script_dir, '..', '..');
input_dir = fullfile(project_root, 'data', 'raw', 'Xixi_new');
output_dir = fullfile(project_root, 'data', 'interim');
output_file = fullfile(output_dir, 'Xixi_new_merged.mat');

if ~isfolder(output_dir)
    mkdir(output_dir);
end

session_days = [260707, 260708, 260709, 260710, 260711, 260712, 260713, 260717];
file_suffix = '_Xixi_mvb_mask_layer3_v260703';

required_bhv_fields = {
    'Eye', 'TrialDateTime', 'VariableChanges', 'best_path', 'condition', ...
    'event_marker_time', 'outcome', 'sample', 'trial_error', 'trial_num', ...
    'unfix_shape_contrast_level'
};
required_mask_fields = {
    'mask_num', 'noise_line_length', 'noise_line_width', ...
    'loc_1_xy', 'loc_1_ang', 'loc_2_xy', 'loc_2_ang', ...
    'loc_3_xy', 'loc_3_ang', 'loc_4_xy', 'loc_4_ang', ...
    'loc_5_xy', 'loc_5_ang', 'loc_6_xy', 'loc_6_ang', ...
    'loc_7_xy', 'loc_7_ang', 'loc_8_xy', 'loc_8_ang', ...
    'loc_9_xy', 'loc_9_ang', 'loc_10_xy', 'loc_10_ang', ...
    'loc_11_xy', 'loc_11_ang', 'loc_12_xy', 'loc_12_ang', ...
    'loc_13_xy', 'loc_13_ang', 'loc_14_xy', 'loc_14_ang'
};

template_file = fullfile(input_dir, ...
    [num2str(session_days(1)), file_suffix, '_mask_params.mat']);
template_data = load(template_file, 'mask_para');
if ~isfield(template_data, 'mask_para') || isempty(template_data.mask_para)
    error('Mask parameter template is missing or empty: %s', template_file);
end
empty_mask = template_data.mask_para(1);
for field_idx = 1:numel(required_mask_fields)
    empty_mask.(required_mask_fields{field_idx}) = [];
end

BHV_merged = struct([]);
mask_para_merged = repmat(empty_mask, 0, 1);
has_mask_para = false(0, 1);
session_day = zeros(0, 1);
session_trial_index = zeros(0, 1);
session_info = struct( ...
    'day', {}, ...
    'bhv_file', {}, ...
    'mask_file', {}, ...
    'n_trials', {}, ...
    'has_mask_file', {} ...
);

fprintf('==================================================\n');
fprintf('Merging Xixi_new sessions\n');
fprintf('==================================================\n\n');

for session_idx = 1:numel(session_days)
    day = session_days(session_idx);
    stem = [num2str(day), file_suffix];
    bhv_file = fullfile(input_dir, [stem, '.mat']);
    mask_file = fullfile(input_dir, [stem, '_mask_params.mat']);

    if ~isfile(bhv_file)
        error('Missing BHV file: %s', bhv_file);
    end

    bhv_data = load(bhv_file, 'BHV');
    if ~isfield(bhv_data, 'BHV') || isempty(bhv_data.BHV)
        error('BHV is missing or empty: %s', bhv_file);
    end
    bhv = bhv_data.BHV(:);
    assert_required_fields(bhv, required_bhv_fields, bhv_file);
    n_trials = numel(bhv);

    day_values = num2cell(repmat(day, n_trials, 1));
    session_values = num2cell(repmat(session_idx, n_trials, 1));
    trial_values = num2cell((1:n_trials)');
    [bhv.day] = day_values{:};
    [bhv.source_session_index] = session_values{:};
    [bhv.session_trial_index] = trial_values{:};

    if isempty(BHV_merged)
        BHV_merged = bhv;
    else
        bhv = orderfields(bhv, BHV_merged);
        BHV_merged = [BHV_merged; bhv]; %#ok<AGROW>
    end

    if isfile(mask_file)
        mask_data = load(mask_file, 'mask_para');
        if ~isfield(mask_data, 'mask_para') || isempty(mask_data.mask_para)
            error('mask_para is missing or empty: %s', mask_file);
        end
        mask_para = mask_data.mask_para(:);
        assert_required_fields(mask_para, required_mask_fields, mask_file);
        if numel(mask_para) ~= n_trials
            error('Trial mismatch for day %d: BHV=%d, mask_para=%d', ...
                day, n_trials, numel(mask_para));
        end
        mask_para = orderfields(mask_para, empty_mask);
        mask_available = true(n_trials, 1);
        mask_file_name = [stem, '_mask_params.mat'];
    else
        mask_para = repmat(empty_mask, n_trials, 1);
        mask_available = false(n_trials, 1);
        mask_file_name = '';
        warning('No mask parameter file for day %d; aligned empty entries were inserted.', day);
    end

    mask_para_merged = [mask_para_merged; mask_para]; %#ok<AGROW>
    has_mask_para = [has_mask_para; mask_available]; %#ok<AGROW>
    session_day = [session_day; repmat(day, n_trials, 1)]; %#ok<AGROW>
    session_trial_index = [session_trial_index; (1:n_trials)']; %#ok<AGROW>

    session_info(session_idx).day = day;
    session_info(session_idx).bhv_file = [stem, '.mat'];
    session_info(session_idx).mask_file = mask_file_name;
    session_info(session_idx).n_trials = n_trials;
    session_info(session_idx).has_mask_file = isfile(mask_file);

    fprintf('Day %d: BHV=%d, mask=%d\n', ...
        day, n_trials, sum(mask_available));
end

n_total = numel(BHV_merged);
if numel(mask_para_merged) ~= n_total || numel(has_mask_para) ~= n_total
    error('Merged trial alignment failed: BHV=%d, mask=%d, flags=%d', ...
        n_total, numel(mask_para_merged), numel(has_mask_para));
end

save(output_file, ...
    'BHV_merged', 'mask_para_merged', 'has_mask_para', ...
    'session_day', 'session_trial_index', 'session_info', '-v7.3');

fprintf('\nSaved: %s\n', output_file);
fprintf('Total trials: %d\n', n_total);
fprintf('Trials with mask parameters: %d\n', sum(has_mask_para));
fprintf('Trials without mask parameters: %d\n', sum(~has_mask_para));


function assert_required_fields(records, required_fields, source_file)
    available_fields = fieldnames(records);
    missing_fields = setdiff(required_fields, available_fields);
    if ~isempty(missing_fields)
        error('Missing fields in %s: %s', source_file, strjoin(missing_fields, ', '));
    end
end
