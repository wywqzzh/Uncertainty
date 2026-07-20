% export_xixi_new_fixations.m
% Convert merged Xixi_new eye traces into the standard interim CSV schema.

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
project_root = fullfile(script_dir, '..', '..');
input_file = fullfile(project_root, 'data', 'interim', 'Xixi_new_merged.mat');
output_file = fullfile(project_root, 'data', 'interim', 'Xixi_new_merged.csv');

eye_sample_period_ms = 10.0;
exploration_start_code = 20;
exploration_end_code = 22;

if ~isfile(input_file)
    error('Merged input does not exist: %s', input_file);
end

data = load(input_file, 'BHV_merged');
if ~isfield(data, 'BHV_merged') || isempty(data.BHV_merged)
    error('BHV_merged is missing or empty: %s', input_file);
end
BHV = data.BHV_merged(:);
n_trials = numel(BHV);

day = zeros(n_trials, 1);
trial_num = zeros(n_trials, 1);
condition = zeros(n_trials, 1);
trial_error = zeros(n_trials, 1);
sample = strings(n_trials, 1);
lookLoca_raw = strings(n_trials, 1);
lookLoca = strings(n_trials, 1);
lookValue_raw = strings(n_trials, 1);
lookValue = strings(n_trials, 1);
exploration_length = zeros(n_trials, 1);
outcome = strings(n_trials, 1);
chosen_path = strings(n_trials, 1);
chosen_path_reward = zeros(n_trials, 1);
best_path = strings(n_trials, 1);
optimal_path = strings(n_trials, 1);
optimal_path_reward = zeros(n_trials, 1);
is_optimal = false(n_trials, 1);
event_marker_time = strings(n_trials, 1);

fprintf('==================================================\n');
fprintf('Extracting Xixi_new fixation sequences\n');
fprintf('==================================================\n\n');

for trial_idx = 1:n_trials
    trial = BHV(trial_idx);
    rewards = double(trial.sample(:)');
    if numel(rewards) ~= 14
        error('Trial %d has %d rewards; expected 14.', trial_idx, numel(rewards));
    end

    fixation_seq = extract_fixation_sequence( ...
        trial, eye_sample_period_ms, exploration_start_code, exploration_end_code);
    fixation_values = rewards(fixation_seq);

    outcome_vector = double(trial.outcome(:)');
    best_vector = double(trial.best_path(:)');
    chosen_nodes = find(outcome_vector == 1);
    optimal_nodes = find(best_vector == 1);

    day(trial_idx) = double(trial.day);
    trial_num(trial_idx) = double(trial.trial_num);
    condition(trial_idx) = double(trial.condition);
    trial_error(trial_idx) = double(trial.trial_error);
    sample(trial_idx) = jsonencode(rewards);
    % These legacy encoded columns are derived from Eye. The normalized
    % lookLoca/lookValue columns below are the model-ready values.
    lookLoca_raw(trial_idx) = jsonencode(fixation_seq + 100);
    lookLoca(trial_idx) = jsonencode(fixation_seq);
    lookValue_raw(trial_idx) = jsonencode(fixation_values + 90);
    lookValue(trial_idx) = jsonencode(fixation_values);
    exploration_length(trial_idx) = numel(fixation_seq);
    outcome(trial_idx) = jsonencode(outcome_vector);
    chosen_path(trial_idx) = jsonencode(chosen_nodes);
    best_path(trial_idx) = jsonencode(best_vector);
    optimal_path(trial_idx) = jsonencode(optimal_nodes);
    event_marker_time(trial_idx) = encode_event_markers(trial.event_marker_time);

    if numel(chosen_nodes) == 3
        chosen_path_reward(trial_idx) = sum(rewards(chosen_nodes));
    end
    if numel(optimal_nodes) == 3
        optimal_path_reward(trial_idx) = sum(rewards(optimal_nodes));
    end
    is_optimal(trial_idx) = isequal(chosen_nodes, optimal_nodes) && numel(chosen_nodes) == 3;
end

output_table = table( ...
    day, trial_num, condition, trial_error, sample, ...
    lookLoca_raw, lookLoca, lookValue_raw, lookValue, exploration_length, ...
    outcome, chosen_path, chosen_path_reward, best_path, optimal_path, ...
    optimal_path_reward, is_optimal, event_marker_time ...
);
writetable(output_table, output_file, 'Delimiter', ',');

lengths = output_table.exploration_length;
fprintf('Saved: %s\n', output_file);
fprintf('Trials: %d\n', n_trials);
fprintf('Empty fixation sequences: %d\n', sum(lengths == 0));
fprintf('Mean fixation sequence length: %.3f\n', mean(lengths));
fprintf('Median fixation sequence length: %.3f\n', median(lengths));


function fixation_seq = extract_fixation_sequence( ...
    trial, sample_period_ms, start_code, end_code)
    markers = double(trial.event_marker_time);
    if isempty(markers)
        fixation_seq = zeros(1, 0);
        return;
    end
    if size(markers, 2) ~= 2 && size(markers, 1) == 2
        markers = markers';
    end
    if size(markers, 2) ~= 2
        error('event_marker_time must have two columns.');
    end

    start_times = markers(markers(:, 1) == start_code, 2);
    if isempty(start_times)
        fixation_seq = zeros(1, 0);
        return;
    end
    start_time = start_times(1);
    end_times = markers(markers(:, 1) == end_code & markers(:, 2) > start_time, 2);
    if isempty(end_times)
        fixation_seq = zeros(1, 0);
        return;
    end
    end_time = end_times(1);

    eye = double(trial.Eye);
    if isempty(eye)
        fixation_seq = zeros(1, 0);
        return;
    end
    if size(eye, 2) ~= 2 && size(eye, 1) == 2
        eye = eye';
    end
    if size(eye, 2) ~= 2
        error('Eye must have two columns.');
    end

    sample_times = (1:size(eye, 1))' * sample_period_ms;
    in_window = sample_times >= start_time & sample_times <= end_time;
    eye = eye(in_window, :);
    sample_times = sample_times(in_window);
    if isempty(eye)
        fixation_seq = zeros(1, 0);
        return;
    end

    changes = trial.VariableChanges;
    edge_length = read_positive_scalar(changes, 'target_dist', 5.0);
    reveal_radius = read_positive_scalar(changes, 'reveal_radius', 2.5);
    reveal_hold_time = read_positive_scalar(changes, 'reveal_hold_time', 40.0);
    node_coords = task_node_coordinates(edge_length);

    distance_sq = (eye(:, 1) - node_coords(:, 1)').^2 + ...
        (eye(:, 2) - node_coords(:, 2)').^2;
    [minimum_distance_sq, labels] = min(distance_sq, [], 2);
    labels(minimum_distance_sq > reveal_radius^2 | ~isfinite(minimum_distance_sq)) = 0;

    run_starts = [1; find(diff(labels) ~= 0) + 1];
    run_ends = [run_starts(2:end) - 1; numel(labels)];
    fixation_seq = zeros(1, 0);
    for run_idx = 1:numel(run_starts)
        node = labels(run_starts(run_idx));
        if node == 0
            continue;
        end
        duration_ms = sample_times(run_ends(run_idx)) - sample_times(run_starts(run_idx));
        if duration_ms >= reveal_hold_time
            fixation_seq(end + 1) = node; %#ok<AGROW>
        end
    end
end


function value = read_positive_scalar(changes, field_name, default_value)
    value = default_value;
    if isstruct(changes) && isfield(changes, field_name)
        candidate = double(changes.(field_name));
        if isscalar(candidate) && isfinite(candidate) && candidate > 0
            value = candidate;
        end
    end
end


function coords = task_node_coordinates(l)
    a = 1 + sqrt(3) / 2;
    coords = [ ...
        -1, 0; ...
         1, 0; ...
        -a, 0.5; ...
        -a, -0.5; ...
         a, 0.5; ...
         a, -0.5; ...
        -(a + cosd(15)), 0.5 - sind(15); ...
        -(a + cosd(75)), 0.5 + sind(75); ...
        -(a + cosd(75)), -(0.5 + sind(75)); ...
        -(a + cosd(15)), -(0.5 - sind(15)); ...
         a + cosd(75), 0.5 + sind(75); ...
         a + cosd(15), 0.5 - sind(15); ...
         a + cosd(15), -(0.5 - sind(15)); ...
         a + cosd(75), -(0.5 + sind(75)) ...
    ] * l;
end


function encoded = encode_event_markers(markers)
    markers = double(markers);
    if isempty(markers)
        encoded = "[]";
        return;
    end
    if size(markers, 2) == 2
        markers = markers';
    end
    encoded = jsonencode(markers);
end
