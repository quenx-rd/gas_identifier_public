import pandas as pd
import csv
import os
import random
import numpy as np
import tensorflow as tf
import joblib
from sklearn.decomposition import PCA
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph

import f0_def


def get_fname_dataset(s_idx):
  return f0_def.D_DATASET + '/' + 'split' + str(s_idx) + f0_def.F_EXT_DATASET


def get_fname_dataset_info(s_idx):
  return f0_def.D_DATASET + '/' + 'split' + str(s_idx) + f0_def.F_EXT_DATASET_INFO


def get_fname_log(model_name):
  return f0_def.D_LOGS + '/' + model_name + f0_def.F_EXT_LOG


def get_fname_model(model_name, s_idx):
  ext = ''
  name = ''
  if model_name == f0_def.MODEL_NAME_CLASS:
    name = model_name
    ext = f0_def.F_EXT_MODEL
  elif model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
    ext = f0_def.F_EXT_MODEL
  elif model_name in [f0_def.MODEL_NAME_KNN,
                      f0_def.MODEL_NAME_LSVM,
                      f0_def.MODEL_NAME_KSVM,
                      f0_def.MODEL_NAME_LDA,
                      f0_def.MODEL_NAME_MLP,
                      f0_def.MODEL_NAME_RF,
                      f0_def.MODEL_NAME_DT,
                      f0_def.MODEL_NAME_GNB,
                      f0_def.MODEL_NAME_QDA,
                      f0_def.MODEL_NAME_GB,
                      f0_def.MODEL_NAME_LR]:
    name = model_name
    ext = f0_def.F_EXT_MODEL_ML
  else:
    ext = ''
  return f0_def.D_MODELS + '/' + name + '_split' + str(s_idx) + ext


def get_fname_model_img(model_name):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_MODELS + '/' + name + f0_def.F_EXT_MODEL_IMG


def get_fname_model_summ(model_name):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_MODELS + '/' + name + f0_def.F_EXT_MODEL_SUMM


def get_fname_model_metrics(model_name):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_MODELS + '/' + name + f0_def.F_EXT_MODEL_METRICS


def get_fname_ckpt(model_name, s_idx):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_TRAIN + '/' + name + '_split' + str(s_idx) + f0_def.F_EXT_CKPT


def get_fname_train_pca(s_idx):
  return f0_def.D_TRAIN + '/' + 'split' + str(s_idx) + f0_def.F_EXT_PCA


def get_fname_train_hist(model_name, s_idx):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_TRAIN + '/' + name + '_split' + str(s_idx) + f0_def.F_EXT_HIST


def get_fname_train_hist_img(model_name, s_idx):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_TRAIN + '/' + name + '_split' + str(s_idx) + f0_def.F_EXT_HIST_IMG


def get_fname_k_epsilon(model_name):
  return f0_def.D_EVAL + '/' + model_name + f0_def.F_EXT_K_EPSILON


def get_fname_k_epsilon_img(model_name):
  return f0_def.D_EVAL + '/' + model_name + f0_def.F_EXT_K_EPSILON_IMG


def get_fname_eval_conf_matrix(model_name):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  ext_pca = ''
  if model_name not in [f0_def.MODEL_NAME_CLASS,
                        f0_def.MODEL_NAME_MULTI]:
    ext_pca = 'pca_' if f0_def.USE_PCA else 'nopca_'
  return f0_def.D_EVAL + '/' + ext_pca + name + f0_def.F_EXT_CONF_MATRIX


def get_fname_eval_residual(model_name):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_EVAL + '/' + name + f0_def.F_EXT_RESIDUAL


def get_fname_eval_gases_comp(model_name):
  name = model_name
  if model_name == f0_def.MODEL_NAME_MULTI:
    name = model_name + '_' + f0_def.MODEL_MULTI_SOL_SEL
  return f0_def.D_EVAL + '/' + name + f0_def.F_EXT_GASES_COMP


def get_fname_vis_feats(method, dims):
  return f0_def.D_EVAL + '/' + method + '_' + str(dims) + 'd' + f0_def.F_EXT_VIS_FEATS


def save_train_hist(history, history_file):
  # Convert the history to a Pandas DataFrame
  history_df = pd.DataFrame(history.history)
  # Save DataFrame to CSV without the epoch column
  history_df.to_csv(history_file, index=False)


def load_train_hist(history_file):
  return pd.read_csv(history_file)


def print_and_save(model_name, line, create_new=False):
  fname = get_fname_log(model_name)
  print(line)
  mode = 'w' if create_new else 'a'
  with open(fname, mode) as file:
    file.write(str(line))
    file.write('\n')


def save_to_csv(fname, line, create_new=False):
  mode = 'w' if create_new else 'a'
  with open(fname, mode, newline='') as file:
    writer = csv.writer(file)
    writer.writerow(line)


def set_random_seeds(seed=42):
  os.environ["PYTHONHASHSEED"] = str(seed)
  random.seed(seed)
  np.random.seed(seed)
  tf.random.set_seed(seed)
  # Ensures stable GPU computations
  tf.config.experimental.enable_op_determinism()


def num_to_gas_name(gas_num):
  for gas_name, gas_info in f0_def.GASES.items():
    if gas_info['num'] == gas_num:
      return gas_name
  return None  # If no match is found


def train_pca(X_train, s_idx):
  pca = PCA(n_components=f0_def.PCA_COMPONENTS)
  X_train_pca = pca.fit_transform(X_train)
  fn_pca = get_fname_train_pca(s_idx)
  joblib.dump(pca, fn_pca)
  return X_train_pca


def load_pca(X_test, s_idx):
  fn_pca = get_fname_train_pca(s_idx)
  pca = joblib.load(fn_pca)
  X_test = pca.transform(X_test)
  return X_test

# Ref: https://github.com/tokusumi/keras-flops/blob/master/notebooks/flops_calculation_tfkeras.ipynb


def get_flops(model, batch_size=None):
  if batch_size is None:
    batch_size = 1

  # Convert the tuple shape to a list before concatenation
  input_shape = list(model.inputs[0].shape[1:])
  real_model = tf.function(model).get_concrete_function(
    tf.TensorSpec([batch_size] + input_shape, model.inputs[0].dtype))
  frozen_func, graph_def = convert_variables_to_constants_v2_as_graph(
    real_model)

  run_meta = tf.compat.v1.RunMetadata()
  opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
  flops = tf.compat.v1.profiler.profile(graph=frozen_func.graph,
                                        run_meta=run_meta, cmd='op', options=opts)
  return flops.total_float_ops


def cal_model_metrics(model):
  num_params = model.count_params()
  flops = get_flops(model, batch_size=1)  # batch_size=1 for single input
  macs = flops // 2
  return [num_params, flops, macs]
