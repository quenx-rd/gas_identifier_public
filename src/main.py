# %%
import time
import numpy as np

import f0_def
import f1_util
import f3_preproc
import f5_train
import f6_eval
import f2_draw
import f7_ft

if __name__ == '__main__':
  # Start time
  start_time = time.time()

  model_name = f0_def.MODEL_NAME_MULTI

  f2_draw.draw_and_save_line(model_name, ' GAS IDENTIFIER ', '', '=', '>')

  f1_util.print_and_save(model_name, 'Create log file.', create_new=True)

  # Flags:
  # nt: need_to
  nt_plot_raw_data = False
  nt_gen_and_split_samples = False
  nt_find_best_k_epsilon = False

  # Plot raw data
  if nt_plot_raw_data:
    f2_draw.plot_raw_data(model_name)

  # Generate samples
  if nt_gen_and_split_samples:
    f1_util.print_and_save(model_name, 'Generate samples.')
    f3_preproc.gen_samples_all_files(model_name)
    # ff_util.print_and_save(model_name, 'Plot all samples.')
    # ff_drawing.plot_samples_all(model_name)
    # ff_util.print_and_save(model_name, 'Plot 1st samples.')
    # ff_drawing.plot_1stsample_all(model_name)
    f1_util.print_and_save(model_name, 'Split and save K-splits to files.')
    f3_preproc.split_and_save_dataset(model_name)

  # Find best custom loss function factors
  if nt_find_best_k_epsilon:
    f1_util.print_and_save(
      model_name, 'Find best custom loss function factors.', create_new=True)
    k_vals = np.linspace(0.0, 1.0, 11)
    eps_vals = np.array([0.0, 1e-4, 1e-3, 1e-2])
    f7_ft.find_best_k_epsilon(model_name=model_name,
                              k_vals=k_vals, eps_vals=eps_vals)
    f2_draw.plot_k_epsilon_heatmaps(model_name)

  # Train and evaluate
  if not any([nt_find_best_k_epsilon]):
    f1_util.print_and_save(model_name, 'Train cross validation.')
    loss_weights = [0.0, 0.0]
    if f0_def.MODEL_MULTI_SOL_SEL in [f0_def.MODEL_MULTI_SOL_SHARED, f0_def.MODEL_MULTI_SOL_CONCAT]:
      loss_weights = [0.2, 0.2]
    elif f0_def.MODEL_MULTI_SOL_SEL == f0_def.MODEL_MULTI_SOL_ATTN:
      loss_weights = [0.0, 1.0]
    if f5_train.train_ksplits(model_name=model_name,
                              k=0.4, eps=1e-3,
                              loss_weights=loss_weights):
      f1_util.print_and_save(model_name, 'Evaluate cross validation.')
      f6_eval.evaluate_ksplits(model_name)

  f2_draw.draw_and_save_line(model_name, ' GAS IDENTIFIER ', '<', '=', '')

  # End time
  end_time = time.time()
  # Calculate elapsed time
  elapsed_time = end_time - start_time
  minutes = int(elapsed_time // 60)  # Integer division to get minutes
  seconds = int(elapsed_time % 60)  # Remainder to get seconds
  f1_util.print_and_save(model_name, f'Elapsed time: {minutes}m:{seconds}s')
