# FT: Fine-Tuning

import f0_def
import f1_util
import f5_train
import f6_eval


def find_best_k_epsilon(model_name, k_vals, eps_vals):
  if (model_name != f0_def.MODEL_NAME_MULTI):
    raise ValueError('This function is only for multi-tasks model.')
  # Only use regression branch
  loss_weights = [0, 1]

  fn_k_eps = f1_util.get_fname_k_epsilon(model_name)
  f1_util.save_to_csv(fn_k_eps,
                      line=['no.',
                            f0_def.F_COL_K,
                            f0_def.F_COL_EPSILON,
                            f0_def.F_COL_METRIC_ACC,
                            f0_def.F_COL_METRIC_PREC,
                            f0_def.F_COL_METRIC_REC,
                            f0_def.F_COL_METRIC_F1,
                            f0_def.F_COL_METRIC_MAPE,
                            f0_def.F_COL_METRIC_MAE,
                            f0_def.F_COL_METRIC_STD_DEV],
                      create_new=True)
  results = []
  for i, k in enumerate(k_vals):
    for j, eps in enumerate(eps_vals):
      idx = i * len(eps_vals) + j
      f1_util.print_and_save(model_name,
                             f'No. {idx + 1}: k = {k}, epsilon = {eps}')
      f1_util.print_and_save(model_name, 'Train cross validation.')
      if f5_train.train_ksplits(model_name=model_name,
                                k=k, eps=eps,
                                loss_weights=loss_weights
                                ):
        f1_util.print_and_save(model_name, 'Evaluate cross validation.')
        metrics = f6_eval.evaluate_ksplits(model_name)
        f1_util.save_to_csv(fn_k_eps, line=[idx + 1, k, eps] + metrics)
        # Append k, epsilon and mape
        results.append([k, eps, metrics[1]])

  # Find minimum mape
  best_result = min(results, key=lambda x: x[2])
  best_k, best_eps, best_mape = best_result
  f1_util.print_and_save(model_name,
                         f'Best result: k={best_k},'
                         f' epsilon={best_eps}, mape={best_mape}')

  return best_k, best_eps
