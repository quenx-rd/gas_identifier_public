import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, mean_absolute_error, \
  mean_squared_error, mean_absolute_percentage_error
import numpy as np
import pandas as pd
import os

import f0_def
import f1_util
import f3_preproc


# Set SHOW_PLOT environment variable to 0 to disable showing plots
if os.getenv('SHOW_PLOT', '1') == '0':
  print('SHOW_PLOT is set to 0, plots will not be shown.')
  matplotlib.use('Agg')  # Non-interactive backend
else:
  print('SHOW_PLOT is set to 1, plots will be shown.')


def set_grid(plt_or_axs):
  """
  Set grid and minor ticks for a plot or axes object.
  """
  plt_or_axs.grid(True)
  plt_or_axs.minorticks_on()
  plt_or_axs.grid(which='minor', color='lightgray', linestyle='--',
                  linewidth=0.5)


def draw_and_save_line(model_name, str, begin, body, end):
  # begin----- str -----end
  LINE_LEN = 50
  chars_num = LINE_LEN - len(begin) - len(end) - len(str)
  chars_half = chars_num // 2 * body
  f1_util.print_and_save(
    model_name, begin + chars_half + str + chars_half + end)


def plot_raw_data_file(raw_data, title, axs):
  x = np.arange(raw_data.shape[0])
  for col in np.arange(raw_data.shape[1]):
    scatter = axs.scatter([], [], label='S' + str(col + 1), s=80)
    axs.scatter(x, raw_data[:, col], label=None, color=scatter.get_edgecolor(),
                marker='o', s=2)
  axs.set_title(title)
  axs.legend(loc='upper left')
  # set_grid(axs)


def plot_raw_data_all_files():
  PLOTS_COLS = len(f0_def.GASES)
  PLOTS_ROWS = max(len(f0_def.GASES[gas]['data']) for gas in
                   f0_def.GASES)

  fig, axs = plt.subplots(PLOTS_ROWS, PLOTS_COLS,
                          figsize=(PLOTS_COLS * 4, PLOTS_ROWS * 3))
  axs = np.atleast_2d(axs)  # Ensure axs is always a 2D array

  for col, gas in enumerate(f0_def.GASES):
    for row, exp in enumerate(f0_def.GASES[gas]['data']):
      raw_data = f3_preproc.read_raw_data(exp['file'])
      plot_raw_data_file(raw_data, exp['file'], axs[row, col])
  plt.tight_layout()
  plt.show()


def plot_raw_data_file_sel(raw_data, sensors, starting_points, title, axs):
  x = np.arange(raw_data.shape[0])
  idx = np.zeros(raw_data.shape[0], dtype=bool)
  for start in starting_points:
    idx |= ((x >= start) & (x < (start + f0_def.POINTS_PER_SAMP_ORIG)))
  for col in np.arange(raw_data.shape[1]):
    if (col + 1) not in sensors:
      continue
    scatter = axs.scatter([], [], label='S' + str(col + 1), s=80)
    axs.scatter(x[idx], raw_data[idx, col], label=None,
                color=scatter.get_edgecolor(), marker='o', s=2)
  axs.set_title(title)
  axs.legend(loc='upper left')
  set_grid(axs)


def plot_raw_data_all_files_sel():
  PLOTS_COLS = len(f0_def.GASES)
  PLOTS_ROWS = max(len(f0_def.GASES[gas]['data']) for gas in f0_def.GASES)

  fig, axs = plt.subplots(PLOTS_ROWS, PLOTS_COLS,
                          figsize=(PLOTS_COLS * 5, PLOTS_ROWS * 3))
  axs = np.atleast_2d(axs)  # Ensure axs is always a 2D array

  for col, gas in enumerate(f0_def.GASES):
    for row, exp in enumerate(f0_def.GASES[gas]['data']):
      raw_data = f3_preproc.read_raw_data(exp['file'])
      sensors = np.arange(1, 9)
      start_points = np.array([conc['start_point'] for conc in exp['concs']])
      plot_raw_data_file_sel(
          raw_data, sensors, start_points, exp['file'], axs[row, col])
  plt.tight_layout()
  plt.show()


def plot_raw_data(model_name):
  f1_util.print_and_save(model_name, 'Plot raw data.')
  plot_raw_data_all_files()
  f1_util.print_and_save(model_name, 'Plot raw data with selection.')
  plot_raw_data_all_files_sel()


def plot_samples_sel(x, sel_samples_idxes, title):
  GAP = 50
  plt.figure(figsize=(5 * len(sel_samples_idxes), 3))
  times = np.arange(x.shape[1])
  scatters = [plt.scatter([], [], label=f'S{j + 1}', s=80)
              for j in range(x.shape[2])]

  for i, idx in enumerate(sel_samples_idxes):
    if idx >= x.shape[0]:
      continue
    for j in range(x.shape[2]):
      plt.scatter(times + i * (times.shape[0] + GAP), x[idx, :, j], label=None,
                  color=scatters[j].get_edgecolor(), marker='o', s=1)

  xticks = np.arange(len(sel_samples_idxes)) * (times.shape[0] + GAP)
  xticklabels = [f'Samples {i}' for i in range(len(sel_samples_idxes))]
  plt.xticks(xticks, xticklabels, ha='left')
  plt.title(title)
  # plt.legend(loc='upper left', ncol=x.shape[2] // 8, framealpha=0.1)
  # set_grid(plt)
  plt.tight_layout()
  plt.show()


def plot_samples_all(model_name):
  idx = 0
  for gas, gas_data in f0_def.GASES.items():
    for exp in gas_data['data']:
      for conc in exp['concs']:
        idx += 1
        x = conc['samples']
        title = f'{idx}. {gas} - {exp["file"]} - {conc["value"]}'
        f1_util.print_and_save(model_name, title)
        f1_util.print_and_save(model_name, x.shape)
        plot_samples_sel(x, np.arange(x.shape[0]), title)


def plot_1stsample_all(model_name):
  idx = 0
  for gas, gas_data in f0_def.GASES.items():
    for exp in gas_data['data']:
      for conc in exp['concs']:
        idx += 1
        x = conc['samples']
        title = f'{idx}. {gas} - {exp["file"]} - {conc["value"]}'
        f1_util.print_and_save(model_name, title)
        f1_util.print_and_save(model_name, x.shape)
        plot_samples_sel(x, [0], title)


def plot_train_hist(model_name, history_df, metric_pairs, fname):
  FSIZE_PLOT_TITLE = 10
  FSIZE_AXIS_TITLE = 12
  FSIZE_AXIS_VALUES = 15

  epochs_range = range(1, len(history_df[metric_pairs[0][0]]) + 1)
  num_pairs = len(metric_pairs)

  # Determine number of rows and columns
  num_cols = min(2, num_pairs)
  num_rows = (num_pairs + num_cols - 1) // num_cols  # Round up for rows

  # Set up subplots: one subplot for each pair
  fig, axes = plt.subplots(
    num_rows, num_cols, figsize=(4 * num_cols, 3 * num_rows))

  axes = axes.flatten()

  y_min = None
  y_max = None
  for i, (col1, col2) in enumerate(metric_pairs):
    if i % 2 == 1:
      if y_min is None and y_max is None:
        y_min = min(history_df[col1].min(), history_df[col2].min())
        y_max = history_df[col2].max()
      else:
        y_min = min(y_min, history_df[col1].min(), history_df[col2].min())
        y_max = max(y_max, history_df[col2].max())

  for i, (col1, col2) in enumerate(metric_pairs):
    ax = axes[i]
    if (col1 is None) or (col2 is None):
      ax.axis('off')
      continue
    ax.plot(epochs_range, history_df[col1], 'b', label=col1)
    ax.plot(epochs_range, history_df[col2], 'r', label=col2)
    ax.set_xlabel('Epochs', fontsize=FSIZE_AXIS_TITLE)
    ax.set_ylabel(col1, fontsize=FSIZE_AXIS_TITLE)
    ax.tick_params(axis='both', which='major', labelsize=FSIZE_AXIS_VALUES)
    ax.locator_params(axis='x', nbins=10)
    leg_loc = 'upper right' if model_name == f0_def.MODEL_NAME_MULTI else 'center right'
    ax.legend(loc=leg_loc, framealpha=0.0, fontsize=FSIZE_AXIS_TITLE)
    ax.set_title(
      f'Training {col1} \n and {col2} Over Epochs', fontsize=FSIZE_PLOT_TITLE)
    # ax.grid(True)  # Use `ax.grid` instead of `set_grid`
    if model_name == f0_def.MODEL_NAME_CLASS:
      if i == 1:  # for loss and val_loss
        ax.set_ylim(0, 3.5)
    elif model_name == f0_def.MODEL_NAME_MULTI:
      if i in [1, 3, 5]:  # for loss
        ax.set_ylim(0, 0.3)
      elif i == 2:  # for mape and val_mape
        ax.set_ylim(0, 80)
      elif i == 4:  # for mape and val_mape
        ax.set_ylim(0, 10)

  # Turn off unused subplots
  for j in range(len(metric_pairs), len(axes)):
    axes[j].axis('off')

  plt.tight_layout()
  plt.savefig(fname, bbox_inches='tight')
  plt.show()


def plot_confusion_matrix(Y_test, Y_pred, classes, metrics, fname):
  cm = confusion_matrix(Y_test, Y_pred)

  # Get metrics
  accuracy, precision, recall, f1 = metrics

  # Create the heatmap for confusion matrix
  plt.figure(figsize=(5, 4))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes,
              yticklabels=classes)
  plt.ylabel('True Label')
  plt.xlabel('Predicted Label')
  plt.title('Confusion Matrix')

  # Add metrics as text annotations
  metrics_text = (
      f'Accuracy: {accuracy:.{f0_def.DECIMAL_PLACES}f}\n'
      f'Precision: {precision:.{f0_def.DECIMAL_PLACES}f}\n'
      f'Recall: {recall:.{f0_def.DECIMAL_PLACES}f}\n'
      f'F1 Score: {f1:.{f0_def.DECIMAL_PLACES}f}'
  )
  plt.gcf().text(1.0, 0.5, metrics_text, fontsize=12,
                 verticalalignment='center', horizontalalignment='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

  plt.tight_layout()
  plt.savefig(fname, bbox_inches='tight')
  plt.show()


def plot_residuals_distribution(Y1_test, Y2_test, Y2_pred, fn_residuals,
                                fn_gases_comparison, rescale=True):
  FSIZE_PLOT_TITLE = 18
  FSIZE_AXIS_TITLE = 18
  FSIZE_AXIS_VALUES = 17

  PLOT_RESIDUALS = False
  gases = np.unique(Y1_test)
  num_gases = len(gases)
  str_recale = ' (Rescaled)' if rescale else ''

  # Initialize a list to store the metrics for each gas
  gas_metrics_list = []

  # Create a figure with three subplots per gas
  num_cols = 3 if PLOT_RESIDUALS else 2
  fig, axes = plt.subplots(num_gases, num_cols,
                           figsize=(4.2 * num_cols, 4 * num_gases),
                           constrained_layout=True)

  for i, gas in enumerate(gases):
    # Filter data for the current gas
    mask = (Y1_test == gas)
    val_true = Y2_test[mask]
    val_pred = Y2_pred[mask]

    # Rescale Y based on gas condition
    scaling_factor = 100 if gas in [0, 1, 2, 3, 4] else 10
    if rescale:
      val_true *= scaling_factor
      val_pred *= scaling_factor

    # Calculate residuals
    residuals = val_true - val_pred
    residual_std = np.std(residuals)

    # Calculate MAPE, MAE and RMSE
    mape = mean_absolute_percentage_error(
      val_true, val_pred) if gas != f0_def.GASES['Air']['num'] else 0
    mae = mean_absolute_error(val_true, val_pred)
    rmse = np.sqrt(mean_squared_error(val_true, val_pred))

    # Add the metrics to the list
    gas_metrics_list.append({
        'Label': f1_util.num_to_gas_name(gas),
        'MAPE': mape,
        'MAE': mae,
        'Std Dev': residual_std
    })

    # Predicted vs. True Plot (Left Subplot)
    ax_pred = axes[i, 0] if num_gases > 1 else axes[0]
    ax_pred.scatter(val_true, val_pred, color='g', alpha=0.3, s=50)
    ax_pred.plot([min(val_true), max(val_true)], [min(val_true), max(val_true)],
                 color='red', linestyle='--')
    ax_pred.set_xlabel('True Values (ppm)', fontsize=FSIZE_AXIS_TITLE)
    ax_pred.set_ylabel('Predicted Values (ppm)', fontsize=FSIZE_AXIS_TITLE)
    ax_pred.tick_params(axis='both', labelsize=FSIZE_AXIS_VALUES)
    ax_pred.locator_params(axis='both', nbins=3)
    # Title: Predicted vs. True Values of ...
    ax_pred.set_title(
      '\n' + f'{f1_util.num_to_gas_name(gas)}', fontsize=FSIZE_PLOT_TITLE)
    # set_grid(ax_pred)

    # Residual Plot (Center Subplot)
    if PLOT_RESIDUALS:
      ax_residual = axes[i, 1] if num_gases > 1 else axes[1]
      ax_residual.scatter(val_true, residuals, color='blue', alpha=0.7, s=40)
      ax_residual.axhline(0, color='r', linestyle='--', lw=2)
      ax_residual.set_xlabel('True Values (ppm)', fontsize=FSIZE_AXIS_TITLE)
      ax_residual.set_ylabel('Residuals (ppm)', fontsize=FSIZE_AXIS_TITLE)
      # Title: Residuals of ...
      ax_residual.set_title('\n' + f'{f1_util.num_to_gas_name(gas)}'
                            + str_recale, fontsize=FSIZE_PLOT_TITLE)

      # Add MAPE, MAE and RMSE as text annotations
      text_str = f'MAPE: {mape:.{f0_def.DECIMAL_PLACES}f}' \
          + f'\nMAE  : {mae:.{f0_def.DECIMAL_PLACES}f}' \
          + f'\nRMSE : {rmse:.{f0_def.DECIMAL_PLACES}f}'
      # ax_residual.text(1.1 * val_true.max(),
      #                 (residuals.max() + residuals.min()) / 2,
      #                 text_str, fontsize=12,
      #                 verticalalignment='center', horizontalalignment='left',
      #                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

      # set_grid(ax_residual)

    # Histogram of Residuals (Right Subplot)
    ax_hist = None
    if PLOT_RESIDUALS:
      ax_hist = axes[i, 2] if num_gases > 1 else axes[2]
    else:
      ax_hist = axes[i, 1] if num_gases > 1 else axes[1]
    bins = None
    if rescale:
      bins = np.arange(-scaling_factor // 10, scaling_factor //
                       10, 0.01 * scaling_factor)
    else:
      bins = np.arange(-1, 1, 0.1)
    sns.histplot(residuals, kde=False, bins=bins, color='blue', ax=ax_hist)
    ax_hist.axvline(0, color='r', linestyle='--', lw=2)
    ax_hist.set_xlabel('Residuals (ppm)', fontsize=FSIZE_AXIS_TITLE)
    ax_hist.set_ylabel('Frequency', fontsize=FSIZE_AXIS_TITLE)
    ax_hist.tick_params(axis='both', labelsize=FSIZE_AXIS_VALUES)
    ax_hist.locator_params(axis='both', nbins=5)
    # Title: Histogram of Residuals of ...
    ax_hist.set_title('\n'
                      + f'{f1_util.num_to_gas_name(gas)}' + str_recale,
                      fontsize=FSIZE_PLOT_TITLE)

    # Add Residual Standard Deviation Text
    text_str = f'Std Dev: {residual_std:.{f0_def.DECIMAL_PLACES}f}'
    # ax_hist.text(0, 10, text_str, fontsize=12,
    #             verticalalignment='bottom', horizontalalignment='center',
    #             bbox=dict(boxstyle='round', facecolor='white', alpha=0.3))
    # set_grid(ax_hist)

  # Calculate total metrics
  mask_no_air = (Y1_test != f0_def.GASES['Air']['num'])
  Y2_test_no_air = Y2_test[mask_no_air]
  Y2_pred_no_air = Y2_pred[mask_no_air]
  mape = mean_absolute_percentage_error(Y2_test_no_air, Y2_pred_no_air)
  mae = mean_absolute_error(Y2_test_no_air, Y2_pred_no_air)
  rmse = np.sqrt(mean_squared_error(Y2_test_no_air, Y2_pred_no_air))
  residual_std = np.std(Y2_test_no_air - Y2_pred_no_air)
  gas_metrics_list.append({
      'Label': 'Total',
      'MAPE': mape,
      'MAE': mae,
      'Std Dev': residual_std
  })

  # Add the total gases metrics to the plot
  text_str = 'Total gases without Air:\n'\
      + f'MAPE   : {mape:.{f0_def.DECIMAL_PLACES}f}\n'\
      + f'MAE     : {mae:.{f0_def.DECIMAL_PLACES}f}\n'\
      + f'RMSE   : {rmse:.{f0_def.DECIMAL_PLACES}f}\n'\
      + f'Std Dev: {residual_std:.{f0_def.DECIMAL_PLACES}f}'
  plt.gcf().text(0.01, -0.01, text_str, fontsize=20,
                 verticalalignment='top', horizontalalignment='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

  # Save the metrics to a CSV file
  metrics_df = pd.DataFrame(gas_metrics_list)
  metrics_df.to_csv(fn_gases_comparison, index=False)

  # Save and show the plot
  plt.savefig(fn_residuals, bbox_inches='tight')
  plt.show()


def plot_k_epsilon_heatmaps(model_name):
  FSIZE_PLOT_TITLE = 18
  FSIZE_AXIS_TITLE = 18
  FSIZE_AXIS_VALUES = 11

  fn_k_eps = f1_util.get_fname_k_epsilon(model_name)
  fn_k_eps_img = f1_util.get_fname_k_epsilon_img(model_name)

  # Read the CSV file
  data = pd.read_csv(fn_k_eps)
  COL_K = f0_def.F_COL_K
  COL_EPS = f0_def.F_COL_EPSILON
  COL_MAPE = f0_def.F_COL_METRIC_MAPE
  COL_MAE = f0_def.F_COL_METRIC_MAE
  COL_STD_DEV = f0_def.F_COL_METRIC_STD_DEV

  # Extract unique weight ranges
  k_range = np.sort(data[COL_K].unique())
  eps_range = np.sort(data[COL_EPS].unique())

  # Initialize matrices for mape, mae, and std dev
  mape_matrix = np.zeros((len(k_range), len(eps_range)))
  mae_matrix = np.zeros((len(k_range), len(eps_range)))
  std_dev_matrix = np.zeros((len(k_range), len(eps_range)))

  # Populate the matrices
  for _, row in data.iterrows():
    idx_class = np.where(k_range == row[COL_K])[0][0]
    idx_reg = np.where(eps_range == row[COL_EPS])[0][0]
    mape_matrix[idx_class, idx_reg] = row[COL_MAPE]
    mae_matrix[idx_class, idx_reg] = row[COL_MAE]
    std_dev_matrix[idx_class, idx_reg] = row[COL_STD_DEV]

  # Plot the heatmaps
  matrix_list = [mape_matrix, mae_matrix, std_dev_matrix]
  title_list = ['MAPE Heatmap', 'MAE Heatmap', 'Std Dev Heatmap']
  heatmaps = zip(matrix_list, title_list)
  fig, axes = plt.subplots(
    1, len(matrix_list), figsize=(6 * len(matrix_list), 5))
  for i, (matrix, title) in enumerate(heatmaps):
    eps_labels = [f'{eps:.1e}' for eps in eps_range]
    sns.heatmap(
      matrix,
      xticklabels=eps_labels,
      yticklabels=np.round(k_range, 3),
      cmap='coolwarm',
      annot=True, annot_kws={'size': 11},
      fmt=f'.{f0_def.DECIMAL_PLACES}f',
      ax=axes[i]
    )
    axes[i].set_title(title, fontsize=FSIZE_PLOT_TITLE)
    axes[i].set_xlabel('Epsilon', fontsize=FSIZE_AXIS_TITLE)
    axes[i].set_ylabel('k', fontsize=FSIZE_AXIS_TITLE)
    axes[i].tick_params(axis='both', labelsize=FSIZE_AXIS_VALUES)

  # Add best K and Epsilon as text annotations
  best_res_mape = data[data[COL_MAPE] == data[COL_MAPE].min()]
  best_k_mae = best_res_mape[COL_K].values[0]
  best_eps_mape = best_res_mape[COL_EPS].values[0]
  best_mape = best_res_mape[COL_MAPE].values[0]

  best_text = f'Best MAPE: {best_mape:.{f0_def.DECIMAL_PLACES}f}' \
      + f' at K: {best_k_mae:.{f0_def.DECIMAL_PLACES}f}' \
      + f' and Epsilon: {best_eps_mape:.{f0_def.DECIMAL_PLACES}f}'

  plt.gcf().text(0, -0.1, best_text, fontsize=20,
                 verticalalignment='center', horizontalalignment='left',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

  # Adjust layout
  plt.tight_layout()
  plt.savefig(fn_k_eps_img, bbox_inches='tight')
  plt.show()
