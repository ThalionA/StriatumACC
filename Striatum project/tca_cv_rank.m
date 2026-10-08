function cv = tca_cv_rank(X, ranks, opts)
% TCA_CV_RANK  Choose the rank of a nonnegative CP model by held-out entries.
%
%   cv = tca_cv_rank(X, ranks, opts)
%
% X      [units x bins x trials] firing rates (NaN = missing, never scored).
% ranks  ranks to test, e.g. 1:8.
% opts   .holdout  (0.1) fraction of (unit, trial) profiles held out per replicate
%        .n_reps   (5)   replicates, each with a new mask and a new init
%        .maxiters (500) multiplicative-update iterations
%        .seed     (42)
%
% Each replicate holds out whole spatial profiles: a random set of (unit,
% trial) pairs, all bins. Each unit is scaled to [0,1] using its TRAINING
% entries only (the min-max the BIC pipeline applies to the whole tensor). A
% rank-R nonnegative CP is fitted to the training entries only (masked
% multiplicative updates: cp_nmu's algorithm with a 0/1 weight on every
% entry) and scored on the held-out ones, relative to their variance.
% Why profiles and not single entries (2026-10-08): with a "speckled"
% holdout of random entries (Williams et al. 2018) the held-out error fell
% monotonically to rank 8 on every real tensor, because neighbouring 5 cm
% bins let any extra component interpolate the gap.
%
% cv.ranks, cv.test_err / cv.train_err [n_reps x n_ranks], and cv.best_rank:
% the smallest rank whose mean test error is within 1 SE of the minimum.
%
% Created 2026-10-08.

    if nargin < 3, opts = struct(); end
    defaults = struct('holdout', 0.1, 'n_reps', 5, 'maxiters', 500, 'seed', 42);
    for f = fieldnames(defaults)'
        if ~isfield(opts, f{1}), opts.(f{1}) = defaults.(f{1}); end
    end
    rng(opts.seed, 'twister');

    [I, J, K] = size(X);
    observed  = ~isnan(X);
    test_err  = nan(opts.n_reps, numel(ranks));
    train_err = nan(opts.n_reps, numel(ranks));

    for rep = 1:opts.n_reps
        test  = observed & repmat(rand(I, 1, K) < opts.holdout, 1, J, 1);
        train = observed & ~test;

        X_train = X;
        X_train(~train) = NaN;
        lo = min(reshape(X_train, I, []), [], 2, 'omitnan');
        hi = max(reshape(X_train, I, []), [], 2, 'omitnan');
        span = hi - lo;
        span(span == 0 | isnan(span)) = 1;
        lo(isnan(lo)) = 0;
        Xs = (X - lo) ./ span;
        Xs(~observed) = 0;
        train_mean = mean(Xs(train));

        for r = 1:numel(ranks)
            fit = masked_cp_nmu(Xs, double(train), ranks(r), opts.maxiters);
            test_err(rep, r)  = sum((Xs(test)  - fit(test)).^2)  / sum((Xs(test)  - train_mean).^2);
            train_err(rep, r) = sum((Xs(train) - fit(train)).^2) / sum((Xs(train) - train_mean).^2);
        end
    end

    mean_err = mean(test_err, 1);
    se_err   = std(test_err, 0, 1) / sqrt(opts.n_reps);
    [~, i_min] = min(mean_err);
    cv = struct('ranks', ranks, 'test_err', test_err, 'train_err', train_err, ...
        'best_rank', ranks(find(mean_err <= mean_err(i_min) + se_err(i_min), 1)));
end

function fit = masked_cp_nmu(X, W, R, maxiters)
% Nonnegative CP by multiplicative updates on the weighted loss ||W.*(X - M)||^2
% (Lee & Seung updates with the weight inside both MTTKRP terms).
    U = arrayfun(@(n) rand(size(X, n), R), 1:3, 'UniformOutput', false);
    WX = tensor(W .* X);
    for it = 1:maxiters
        for n = 1:3
            WM = tensor(W .* double(full(ktensor(U))));
            U{n} = U{n} .* mttkrp(WX, U, n) ./ max(mttkrp(WM, U, n), eps);
        end
    end
    fit = double(full(ktensor(U)));
end
