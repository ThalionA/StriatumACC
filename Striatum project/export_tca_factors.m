%% Export rank-R factors of the separate task / control TCA decompositions
% Reads tca_results.all_best_models{R} (the best of 25 inits at that rank)
% from each per-group run and writes one long-format table,
% figures/tca_factors_rank<R>.csv: variant, component, mode
% (neuron/spatial/trial), index, value, plus area and mouse for neuron rows.
% Each spatial and trial factor is scaled to max 1; the neuron factor carries
% the component weight (lambda times the two scale factors).
% R defaults to 3, the cross-validated rank (run_tca_cv_rank, 2026-10-08);
% override with TCA_EXPORT_RANK. Run headless: matlab -batch "export_tca_factors"
R = 3;
if ~isempty(getenv('TCA_EXPORT_RANK')), R = str2double(getenv('TCA_EXPORT_RANK')); end
variants = {'task', 'task_unbalanced', 'control', 'control_unbalanced'};

rows = {};
for v = 1:numel(variants)
    S = load(sprintf('processed_data/tca_outputs_%s.mat', variants{v}), 'tca_results', 'labels_valid');
    M = normalize(S.tca_results.all_best_models{R}, 1);   % unit-norm factors, weight in lambda
    for c = 1:R
        spatial = M.U{2}(:, c); trial = M.U{3}(:, c);
        neuron  = M.U{1}(:, c) * M.lambda(c) * max(spatial) * max(trial);
        spatial = spatial / max(spatial); trial = trial / max(trial);
        for i = 1:numel(neuron)
            rows(end+1, :) = {variants{v}, c, 'neuron', i, neuron(i), ...
                S.labels_valid.area_labels{i}, S.labels_valid.mouse_labels(i)}; %#ok<SAGROW>
        end
        for b = 1:numel(spatial)
            rows(end+1, :) = {variants{v}, c, 'spatial', b, spatial(b), '', NaN}; %#ok<SAGROW>
        end
        for k = 1:numel(trial)
            rows(end+1, :) = {variants{v}, c, 'trial', k, trial(k), '', NaN}; %#ok<SAGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'variant', 'component', 'mode', 'index', 'value', 'area', 'mouse'});
out = sprintf('figures/tca_factors_rank%d.csv', R);
writetable(T, out);
fprintf('Wrote %s (%d rows).\n', out, height(T));
