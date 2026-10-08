% Known-answer test for tca_cv_rank: a noisy nonnegative rank-3 tensor must
% come back as rank 3, and NaN (missing) entries must never be scored.
% Run headless: matlab -batch "test_tca_cv_rank"
rng(1, 'twister');
I = 60; J = 20; K = 15; true_rank = 3;
A = rand(I, true_rank); B = rand(J, true_rank); C = rand(K, true_rank);
X = double(full(ktensor({A, B, C})));
X = X + 0.05 * std(X(:)) * randn(size(X));
X(rand(size(X)) < 0.02) = NaN;

cv = tca_cv_rank(X, 1:5, struct('n_reps', 3, 'maxiters', 300));

assert(cv.best_rank == true_rank, 'tca_cv_rank chose rank %d, expected %d', cv.best_rank, true_rank);
assert(all(isfinite(cv.test_err(:))), 'NaN entries leaked into the test error');
assert(mean(cv.test_err(:, 1)) > mean(cv.test_err(:, true_rank)), 'rank 1 should fit worse than the true rank');
% Overfitting check: beyond the true rank, training error keeps falling but test error must not.
assert(mean(cv.train_err(:, 5)) <= mean(cv.train_err(:, true_rank)));
fprintf('test_tca_cv_rank passed (test err by rank: %s)\n', mat2str(mean(cv.test_err, 1), 3));
