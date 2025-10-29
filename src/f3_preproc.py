import numpy as np
import pandas as pd
import h5py

import f0_def
import f2_draw
import f1_util


def norm01(X_train, axis=(0, 1)):
  val_max = np.max(X_train, axis=axis, keepdims=True)
  val_min = np.min(X_train, axis=axis, keepdims=True)
  X_train = (X_train - val_min) / (val_max - val_min)

  return X_train


def standard_norm(X_train, X_valid, axis=(0, 1)):
  m = np.mean(X_train, axis=axis, keepdims=True)
  st = np.std(X_train, axis=axis, keepdims=True) + 1e-9
  X_train -= m
  X_train /= st
  X_valid -= m
  X_valid /= st
  return X_train, X_valid, m, st


def read_raw_data(file):
  df = pd.read_csv(f0_def.D_RAW_DATA + '/' + file)
  return df.to_numpy()


def gen_samples_file(raw_data, start_point):
  x = []
  for start in np.arange(start_point - f0_def.POINTS_PER_SAMP_ADDED,
                         start_point + 1):
    end = start + f0_def.POINTS_PER_SAMP
    if end > raw_data.shape[0]:
      continue
    x.append(raw_data[start:end, :])
  if len(x) == 0:
    return None
  return np.array(x)


def gen_samples_all_files(model_name):
  cout = 0
  for gas in f0_def.GASES:
    for exp in f0_def.GASES[gas]['data']:
      raw_data = read_raw_data(exp['file'])
      for conc in exp['concs']:
        x = gen_samples_file(raw_data, conc['start_point'])
        if x is None:
          continue
        cout += x.shape[0]
        conc['samples'] = x
  f1_util.print_and_save(model_name, 'Total samples: ' + str(cout))


def append_samples(X, Y1, Y2, gas_num, conc):
  if conc['samples'] is None:
    return X, Y1, Y2

  if X is None or Y1 is None or Y2 is None:
    X = conc['samples']
    Y1 = np.full(conc['samples'].shape[0], gas_num)
    Y2 = np.full(conc['samples'].shape[0], conc['value'])
    return X, Y1, Y2

  if conc['samples'] is None:
    return X, Y1, Y2

  X = np.concatenate((X, conc['samples']), axis=0)
  Y1 = np.concatenate((Y1, np.full(conc['samples'].shape[0], gas_num)), axis=0)
  Y2 = np.concatenate((Y2, np.full(conc['samples'].shape[0], conc['value'])),
                      axis=0)
  return X, Y1, Y2


def create_ksplits():
  # Example of split 1 of cross-validation.
  # Shifting the selection we will have the next split.
  # Don't use the maximum concentration for testing because the model only
  # only interpolates between the minimum and maximum concentrations.
  #  _______________________________________________________
  # |       | Conc0 | Conc1 | Conc2 | Conc3 | Conc4 | Conc5 |
  # |-------------------------------------------------------|
  # | Gas 0 |   x   |       |       |       |       |       |
  # | Gas 1 |       |   x   |       |       |       |       |
  # | Gas 2 |       |       |   x   |       |       |       |
  # | Gas 3 |       |       |       |   x   |       |       |
  # | Gas 4 |       |       |       |       |   x   |       |
  # | Gas 5 |   x   |       |       |       |       |       |
  # | Gas 6 |       |   x   |       |       |       |       |
  # | Gas 7 |       |       |   x   |       |       |       |
  # | Gas 8 |       |       |       |   x   |       |       |
  #  -------------------------------------------------------
  # | x | for testing
  # |   | for training

  # The number of concentrations
  C = len(f0_def.GASES['CO']['data'][0]['concs'])
  # The number of splits
  K = C - 1  # - 1 because the maximum concentration is not used for testing

  ksplits = []

  for s_idx in range(K):
    f_data = {gas: {'test': [], 'train': []} for gas in f0_def.GASES}
    for gas_idx, gas in enumerate(f0_def.GASES):
      f_data[gas]['test'] = [(gas_idx + s_idx) % (C - 1)]
      f_data[gas]['train'] = [j for j in range(
        C) if j not in f_data[gas]['test']]

    ksplits.append(f_data)

  return ksplits


def split_and_save_dataset(model_name):
  # Create splits
  ksplits = create_ksplits()

  for s_idx, f_data in enumerate(ksplits, start=1):
    dataset_info_file = f1_util.get_fname_dataset_info(s_idx)

    f2_draw.draw_and_save_line(
        model_name, f' Generate split {s_idx} ', '', '-', '>')
    for gas in f0_def.GASES:
      f1_util.print_and_save(model_name, f'Train {gas}: {f_data[gas]["train"]}')
      f1_util.print_and_save(model_name, f'Test {gas}: {f_data[gas]["test"]}')

    with open(dataset_info_file, 'w') as f:
      f.write(f'split {s_idx}:\n\n')
      for gas in f0_def.GASES:
        f.write(f'Train {gas}: {f_data[gas]["train"]}\n')
        f.write(f'Test {gas}: {f_data[gas]["test"]}\n')

    X_train, Y1_train, Y2_train = None, None, None
    X_test, Y1_test, Y2_test = None, None, None

    # Split train and test samples
    for gas in f0_def.GASES:
      gas_num = f0_def.GASES[gas]['num']
      # Air is a special case.
      # Air has only one concentration, so I have to prepare 6 experiments for it.
      # Each experiment of Airs is treated as a concentration of 0.
      if gas == 'Air':
        for c_idx in f_data[gas]['train']:
          exp = f0_def.GASES[gas]['data'][c_idx]
          X_train, Y1_train, Y2_train \
              = append_samples(X_train, Y1_train, Y2_train, gas_num,
                               exp['concs'][0])
        for c_idx in f_data[gas]['test']:
          exp = f0_def.GASES[gas]['data'][c_idx]
          X_test, Y1_test, Y2_test \
              = append_samples(X_test, Y1_test, Y2_test, gas_num,
                               exp['concs'][0])
        continue
      for exp in f0_def.GASES[gas]['data']:
        for c_idx in f_data[gas]['train']:
          X_train, Y1_train, Y2_train \
            = append_samples(X_train, Y1_train, Y2_train, gas_num,
                             exp['concs'][c_idx])
        for c_idx in f_data[gas]['test']:
          X_test, Y1_test, Y2_test \
            = append_samples(X_test, Y1_test, Y2_test, gas_num,
                             exp['concs'][c_idx])

    dataset_file = f1_util.get_fname_dataset(s_idx)
    with h5py.File(dataset_file, 'w') as f:
      f.create_dataset(
        name=f0_def.F_DATASET_COL_X_TRAIN, data=X_train)
      f.create_dataset(
        name=f0_def.F_DATASET_COL_Y1_TRAIN, data=Y1_train)
      f.create_dataset(
        name=f0_def.F_DATASET_COL_Y2_TRAIN, data=Y2_train)
      f.create_dataset(
        name=f0_def.F_DATASET_COL_X_TEST, data=X_test)
      f.create_dataset(
        name=f0_def.F_DATASET_COL_Y1_TEST, data=Y1_test)
      f.create_dataset(
        name=f0_def.F_DATASET_COL_Y2_TEST, data=Y2_test)

    f2_draw.draw_and_save_line(model_name, '', '<', '-', '')


def load_dataset(fname):
  try:
    with h5py.File(fname, 'r') as file:
      # Get the data
      X_train = file[f0_def.F_DATASET_COL_X_TRAIN][:]
      Y1_train = file[f0_def.F_DATASET_COL_Y1_TRAIN][:]
      Y2_train = file[f0_def.F_DATASET_COL_Y2_TRAIN][:]
      X_test = file[f0_def.F_DATASET_COL_X_TEST][:]
      Y1_test = file[f0_def.F_DATASET_COL_Y1_TEST][:]
      Y2_test = file[f0_def.F_DATASET_COL_Y2_TEST][:]

      # Rescale the labels whose maximum concentration is 100 to 10 then rescale all labels to 10
      for gas in f0_def.GASES:
        for exp in f0_def.GASES[gas]['data']:
          if exp['concs'][-1]['value'] == 100:
            # Identify the indices of the gas in Y1_train
            class_indices = np.where(
              Y1_train == f0_def.GASES[gas]['num'])[0]
            # Divide Y2_train of that gas by 10
            Y2_train[class_indices] /= 10.0

            # Identify the indices of the gas in Y1_test
            class_indices = np.where(
              Y1_test == f0_def.GASES[gas]['num'])[0]
            # Divide Y2_test of that gas by 10
            Y2_test[class_indices] /= 10.0
      # Divide all Y2_train by 10
      Y2_train /= 10.0
      # Divide all Y2_test by 10
      Y2_test /= 10.0

    return X_train, Y1_train, Y2_train, X_test, Y1_test, Y2_test
  except Exception as e:
    print(f'An error occurred: {e}')
