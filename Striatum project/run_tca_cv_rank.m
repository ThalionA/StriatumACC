%% Cross-validated rank for the separate task / control TCA decompositions
% Reads the tensors Run_TCA_pipeline saved (TCA_MODE=task_only/control_only,
% balanced and unbalanced) and runs tca_cv_rank on each. Writes
% figures/tca_cv_rank.csv (one row per variant x rank x replicate).
% Run headless: matlab -batch "run_tca_cv_rank"   (2026-10-08)
variants = {'task', 'task_unbalanced', 'control', 'control_unbalanced'};
ranks = 1:8;
opts = struct('n_reps', 5, 'maxiters', 300);
if ~isempty(getenv('TCA_CV_VARIANTS')), variants = strsplit(getenv('TCA_CV_VARIANTS'), ','); end

rows = {};
for v = 1:numel(variants)
    f = sprintf('processed_data/tca_outputs_%s.mat', variants{v});
    S = load(f, 'supermouse_combined_valid');
    X = S.supermouse_combined_valid;
    fprintf('%s: tensor %s\n', variants{v}, mat2str(size(X)));
    tic; cv = tca_cv_rank(X, ranks, opts); t = toc;
    fprintf('%s: best rank %d (%.0f s); mean test err %s\n', variants{v}, cv.best_rank, t, ...
        mat2str(mean(cv.test_err, 1), 4));
    for r = 1:numel(ranks)
        for rep = 1:opts.n_reps
            rows(end+1, :) = {variants{v}, ranks(r), rep, cv.test_err(rep, r), cv.train_err(rep, r), cv.best_rank}; %#ok<SAGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'variant', 'rank', 'rep', 'test_err', 'train_err', 'best_rank'});
out = 'figures/tca_cv_rank.csv';
if ~isempty(getenv('TCA_CV_VARIANTS')), out = sprintf('figures/tca_cv_rank_%s.csv', strjoin(variants, '+')); end
writetable(T, out);
fprintf('Wrote %s\n', out);
