import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, \
  f1_score, mean_absolute_error, mean_absolute_percentage_error
import joblib

import f0_def
import f3_preproc
import f2_draw
import f1_util


def evaluate_model(model_name, s_idx, X_test, Y1_test):
  fn_model = f1_util.get_fname_model(model_name, s_idx)
  fn_his = f1_util.get_fname_train_hist(model_name, s_idx)
  fn_his_img = f1_util.get_fname_train_hist_img(model_name, s_idx)

  # Plot training history
  if model_name == f0_def.MODEL_NAME_CLASS:  # ------------------------->
    metric_pairs = [
      (f0_def.METRIC_ACC, 'val_' + f0_def.METRIC_ACC),
      ('loss', 'val_loss')]
    his_df = f1_util.load_train_hist(fn_his)
    f2_draw.plot_train_hist(
      model_name, his_df, metric_pairs, fn_his_img)

  elif model_name == f0_def.MODEL_NAME_MULTI:  # ----------------------->
    metric_accuracy = f0_def.MODEL_MULTI_OUT_CLASS + '_' + f0_def.METRIC_ACC
    metric_mape = f0_def.MODEL_MULTI_OUT_REG + '_' + f0_def.METRIC_MAPE
    loss_class = f0_def.MODEL_MULTI_OUT_CLASS + '_loss'
    loss_reg = f0_def.MODEL_MULTI_OUT_REG + '_loss'

    metric_pairs = [
      (metric_accuracy, 'val_' + metric_accuracy),
      (loss_class, 'val_' + loss_class),
      (metric_mape, 'val_' + metric_mape),
      (loss_reg, 'val_' + loss_reg),
      (metric_mape, 'val_' + metric_mape),
      ('loss', 'val_loss')]
    his_df = f1_util.load_train_hist(fn_his)
    f2_draw.plot_train_hist(
      model_name, his_df, metric_pairs, fn_his_img)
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
                      f0_def.MODEL_NAME_LR]:  # ------------------------>
    pass  # No training history
  else:  # -------------------------------------------------------------------->
    raise ValueError(model_name, 'Invalid model name')

  # Load model
  if model_name in [f0_def.MODEL_NAME_CLASS,
                    f0_def.MODEL_NAME_MULTI]:  # ----------------------->
    model = load_model(fn_model)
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
                      f0_def.MODEL_NAME_LR]:  # ------------------------>
    model = joblib.load(fn_model)

  # Predict
  if model_name == f0_def.MODEL_NAME_CLASS:  # ------------------------->
    Y_pred = model.predict(X_test, verbose=0)
    Y_pred_class = np.argmax(Y_pred, axis=1)
    return [Y_pred_class, None]

  elif model_name == f0_def.MODEL_NAME_MULTI:  # ----------------------->
    # Predict
    Y_pred = model.predict(X_test, verbose=0)
    Y1_pred = Y_pred[0]
    Y2_pred = Y_pred[1].reshape(-1)
    Y1_pred_class = np.argmax(Y1_pred, axis=1)

    return [Y1_pred_class, Y2_pred]

  elif model_name in [f0_def.MODEL_NAME_KNN,
                      f0_def.MODEL_NAME_LSVM,
                      f0_def.MODEL_NAME_KSVM,
                      f0_def.MODEL_NAME_LDA,
                      f0_def.MODEL_NAME_MLP,
                      f0_def.MODEL_NAME_RF,
                      f0_def.MODEL_NAME_DT,
                      f0_def.MODEL_NAME_GNB,
                      f0_def.MODEL_NAME_QDA,
                      f0_def.MODEL_NAME_GB]:  # ------------------------>
    X_test = X_test.reshape(X_test.shape[0], -1)
    if f0_def.USE_PCA:
      X_test = f1_util.load_pca(X_test, s_idx)
    Y_pred = model.predict(X_test)
    return [Y_pred, None]

  elif model_name == f0_def.MODEL_NAME_LR:  # -------------------------->
    X_test = X_test.reshape(X_test.shape[0], -1)
    if f0_def.USE_PCA:
      X_test = f1_util.load_pca(X_test, s_idx)
    # model is a list of models
    Y_pred = np.zeros(len(Y1_test))
    for i in range(len(Y1_test)):
      gas_num = Y1_test[i]
      if gas_num == f0_def.GASES['Air']['num']:
        continue
      Y_pred[i] = model[gas_num].predict([X_test[i]])
    return [None, Y_pred]

  else:  # -------------------------------------------------------------------->
    raise ValueError(model_name, 'Invalid model name')
    return None


def evaluate_ksplits(model_name):
  all_Y1_test, all_Y2_test, all_Y1_pred_class, all_Y2_pred = None, None, None, None
  # Create splits
  ksplits = f3_preproc.create_ksplits()

  for s_idx, f_data in enumerate(ksplits, start=1):
    f2_draw.draw_and_save_line(
      model_name, f' Evaluate split {s_idx} ', '', '-', '>')
    for gas in f0_def.GASES:
      f1_util.print_and_save(
        model_name, f'{gas:<7} - Train: {f_data[gas]["train"]}. Test: {f_data[gas]["test"]}')

    # Load dataset
    fn_dataset = f1_util.get_fname_dataset(s_idx)
    X_train, _, _, X_test, Y1_test, Y2_test = f3_preproc.load_dataset(
      fn_dataset)

    # Preprocess data
    # sel_samples = range(0, 3 * 11, 11)
    # ff_drawing.plot_samples_sel(X_train, sel_samples, 'Oringinal test data')
    X_train, X_test, _, _ = f3_preproc.standard_norm(X_train, X_test)
    # ff_drawing.plot_samples_sel(X_train, sel_samples, 'Normalized test data')

    # Evaluate models
    Y_pred = evaluate_model(model_name, s_idx, X_test, Y1_test)
    all_Y1_test = Y1_test if all_Y1_test is None \
        else np.append(all_Y1_test, Y1_test, axis=0)
    all_Y2_test = Y2_test if all_Y2_test is None \
        else np.append(all_Y2_test, Y2_test, axis=0)
    all_Y1_pred_class = Y_pred[0] if all_Y1_pred_class is None \
        else np.append(all_Y1_pred_class, Y_pred[0], axis=0)
    all_Y2_pred = Y_pred[1] if all_Y2_pred is None \
        else np.append(all_Y2_pred, Y_pred[1], axis=0)

    f2_draw.draw_and_save_line(model_name, '', '<', '-', '')

  fn_cm_img = f1_util.get_fname_eval_conf_matrix(model_name)
  fn_residual_img = f1_util.get_fname_eval_residual(model_name)
  fn_gases_comparison = f1_util.get_fname_eval_gases_comp(model_name)
  metrics_class = []
  metrics_reg = []
  if model_name in [f0_def.MODEL_NAME_CLASS,
                    f0_def.MODEL_NAME_MULTI,
                    f0_def.MODEL_NAME_KNN,
                    f0_def.MODEL_NAME_LSVM,
                    f0_def.MODEL_NAME_KSVM,
                    f0_def.MODEL_NAME_LDA,
                    f0_def.MODEL_NAME_MLP,
                    f0_def.MODEL_NAME_RF,
                    f0_def.MODEL_NAME_DT,
                    f0_def.MODEL_NAME_GNB,
                    f0_def.MODEL_NAME_QDA,
                    f0_def.MODEL_NAME_GB]:
    acc = accuracy_score(all_Y1_test, all_Y1_pred_class)
    pre = precision_score(all_Y1_test, all_Y1_pred_class,
                          average='weighted', zero_division=0)
    rec = recall_score(all_Y1_test, all_Y1_pred_class,
                       average='weighted', zero_division=0)
    f1 = f1_score(all_Y1_test, all_Y1_pred_class,
                  average='weighted', zero_division=0)
    metrics_class = [acc, pre, rec, f1]
    f2_draw.plot_confusion_matrix(Y_test=all_Y1_test,
                                  Y_pred=all_Y1_pred_class,
                                  classes=list(f0_def.GASES.keys()),
                                  metrics=metrics_class,
                                  fname=fn_cm_img)

  if model_name in [f0_def.MODEL_NAME_MULTI,
                    f0_def.MODEL_NAME_LR]:
    mask_no_air = (all_Y1_test != f0_def.GASES['Air']['num'])
    all_Y2_test_no_air = all_Y2_test[mask_no_air]
    all_Y2_pred_no_air = all_Y2_pred[mask_no_air]

    mape = mean_absolute_percentage_error(
      all_Y2_test_no_air, all_Y2_pred_no_air)
    mae = mean_absolute_error(all_Y2_test_no_air, all_Y2_pred_no_air)
    std_dev = np.std(all_Y2_test_no_air - all_Y2_pred_no_air)
    metrics_reg = [mape, mae, std_dev]
    f2_draw.plot_residuals_distribution(Y1_test=all_Y1_test,
                                        Y2_test=all_Y2_test,
                                        Y2_pred=all_Y2_pred,
                                        fn_residuals=fn_residual_img,
                                        fn_gases_comparison=fn_gases_comparison)

  f2_draw.draw_and_save_line(model_name, '', '<', '-', '')
  return metrics_class + metrics_reg
