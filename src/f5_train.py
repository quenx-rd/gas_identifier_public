import tensorflow as tf
from tensorflow.keras.utils import plot_model
from tensorflow.keras import optimizers, losses, callbacks, models
from sklearn.utils import shuffle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, \
  QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
import joblib
import copy

import f0_def
import f1_util
import f2_draw
import f3_preproc
import f4_models


CUSTOM_K = tf.Variable(0, trainable=False, dtype=tf.float32)
CUSTOM_EPSILON = tf.Variable(1e-8, trainable=False, dtype=tf.float32)


@tf.keras.utils.register_keras_serializable()
def custom_weighted_mae_loss(y_true, y_pred):
  weights = 1.0 / tf.pow(y_true + CUSTOM_EPSILON, CUSTOM_K)
  error = tf.abs(y_true - y_pred)
  weighted_mae_loss = tf.reduce_mean(weights * error)
  return weighted_mae_loss


def create_model(model_name, X_train_shape, trained_base_model):
  # Create model
  model = None
  if model_name == f0_def.MODEL_NAME_CLASS:  # ------------------------->
    model = f4_models.create_model_class(
      input_shape=(X_train_shape[1], X_train_shape[2]),
      num_classes=len(f0_def.GASES))

  elif model_name == f0_def.MODEL_NAME_MULTI:  # ----------------------->
    model = f4_models.create_model_multi(
      trained_base_model=trained_base_model,
      input_shape=(X_train_shape[1], X_train_shape[2]),
      num_classes=len(f0_def.GASES))

  elif model_name == f0_def.MODEL_NAME_KNN:  # ------------------------->
    model = KNeighborsClassifier(n_neighbors=5)
  elif model_name == f0_def.MODEL_NAME_LSVM:  # ------------------------>
    model = SVC(kernel='linear')
  elif model_name == f0_def.MODEL_NAME_KSVM:  # ------------------------>
    model = SVC(kernel='rbf')
  elif model_name == f0_def.MODEL_NAME_LDA:  # ------------------------->
    model = LinearDiscriminantAnalysis()
  elif model_name == f0_def.MODEL_NAME_MLP:  # ------------------------->
    model = MLPClassifier(
      hidden_layer_sizes=(64, 32), max_iter=1000)
  elif model_name == f0_def.MODEL_NAME_RF:  # -------------------------->
    model = RandomForestClassifier(n_estimators=100)
  elif model_name == f0_def.MODEL_NAME_DT:  # -------------------------->
    model = DecisionTreeClassifier()
  elif model_name == f0_def.MODEL_NAME_GNB:  # ------------------------->
    model = GaussianNB()
  elif model_name == f0_def.MODEL_NAME_QDA:  # ------------------------->
    model = QuadraticDiscriminantAnalysis(reg_param=0.1)
  elif model_name == f0_def.MODEL_NAME_GB:  # -------------------------->
    model = GradientBoostingClassifier(n_estimators=100)
  elif model_name == f0_def.MODEL_NAME_LR:  # -------------------------->
    model = LinearRegression()
  else:  # -------------------------------------------------------------------->
    model = None
    raise ValueError(model_name, 'Invalid model name')

  # Plot model
  if model_name in [f0_def.MODEL_NAME_CLASS,
                    f0_def.MODEL_NAME_MULTI]:  # ----------------------->
    # Plot model
    model_img_file = f1_util.get_fname_model_img(model_name)
    plot_model(model, to_file=model_img_file, show_shapes=True,
               show_layer_names=True)

    # Save the summary to a file
    model_summary_file = f1_util.get_fname_model_summ(model_name)
    with open(model_summary_file, 'w') as file:
      model.summary(print_fn=lambda x: file.write(x + '\n'))

  return model


def compile_model(model_name, model, k, eps, loss_weights):
  if model_name == f0_def.MODEL_NAME_CLASS:  # ------------------------->
    optimizer = optimizers.Adam(learning_rate=2.8e-3, clipnorm=1.0)
    loss = losses.SparseCategoricalCrossentropy(from_logits=False)
    metrics = [f0_def.METRIC_ACC]
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

  elif model_name == f0_def.MODEL_NAME_MULTI:  # ----------------------->
    if f0_def.MODEL_MULTI_SOL_SEL in [f0_def.MODEL_MULTI_SOL_SHARED,
                                      f0_def.MODEL_MULTI_SOL_CONCAT]:
      learning_rate = 1e-3
    elif f0_def.MODEL_MULTI_SOL_SEL == f0_def.MODEL_MULTI_SOL_ATTN:
      learning_rate = 1e-2
    optimizer = optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    loss_func = None
    if k is not None and eps is not None:
      CUSTOM_K.assign(k)
      CUSTOM_EPSILON.assign(eps)
      loss_func = custom_weighted_mae_loss
    else:
      loss_func = losses.MeanSquaredError(name='MSE')
    loss = [losses.SparseCategoricalCrossentropy(from_logits=False), loss_func]
    metrics = [
        [f0_def.METRIC_ACC],
        [tf.keras.metrics.MeanAbsolutePercentageError(name=f0_def.METRIC_MAPE),
         tf.keras.metrics.MeanAbsoluteError(name=f0_def.METRIC_MAE)]
    ]
    loss_weights = loss_weights,
    model.compile(optimizer=optimizer,
                  loss=loss,
                  loss_weights=loss_weights,
                  metrics=metrics)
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
    pass  # No need to compile

  else:  # -------------------------------------------------------------------->
    model = None
    raise ValueError(model_name, 'Invalid model name')

  return model


def get_callbacks_class(model_name, s_idx, patience):
  fn_ckpt = f1_util.get_fname_ckpt(model_name, s_idx)
  reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.95,
                                          patience=patience // 2, min_lr=1e-12,
                                          verbose=0)
  checkpoint = callbacks.ModelCheckpoint(filepath=fn_ckpt,
                                         save_weights_only=True,
                                         monitor='val_accuracy', mode='max',
                                         save_best_only=True)

  return [reduce_lr, checkpoint], fn_ckpt


def get_callbacks_reg(model_name, s_idx, patience):
  fn_ckpt = f1_util.get_fname_ckpt(model_name, s_idx)
  reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.95,
                                          patience=patience // 2, min_lr=1e-12,
                                          verbose=0)
  checkpoint = callbacks.ModelCheckpoint(filepath=fn_ckpt,
                                         save_weights_only=True,
                                         monitor='val_MAPE',
                                         mode='min', save_best_only=True)

  return [reduce_lr, checkpoint], fn_ckpt


def get_callbacks_multi(model_name, s_idx, patience):
  factor = 0.5
  monitor = 'val_loss'
  mode = 'min'
  if f0_def.MODEL_MULTI_SOL_SEL in [f0_def.MODEL_MULTI_SOL_SHARED,
                                    f0_def.MODEL_MULTI_SOL_CONCAT]:
    factor = 0.95
    monitor = 'val_output_reg_MAPE'
    mode = 'min'
  elif f0_def.MODEL_MULTI_SOL_SEL == f0_def.MODEL_MULTI_SOL_ATTN:
    factor = 0.94
    monitor = 'val_output_reg_MAPE'
    mode = 'min'

  fn_ckpt = f1_util.get_fname_ckpt(model_name, s_idx)
  reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=factor,
                                          patience=patience // 2, min_lr=1e-6,
                                          verbose=0)
  checkpoint = callbacks.ModelCheckpoint(filepath=fn_ckpt,
                                         save_weights_only=True,
                                         monitor=monitor,
                                         mode=mode, save_best_only=True)
  return [reduce_lr, checkpoint], fn_ckpt


def train_model(model_name, model, s_idx,
                X_train, Y1_train, Y2_train, X_test, Y1_test, Y2_test):
  model_file = f1_util.get_fname_model(model_name, s_idx)
  history_file = f1_util.get_fname_train_hist(model_name, s_idx)

  # Check shapes
  f1_util.print_and_save(model_name, f'X_train shape: {X_train.shape}')
  f1_util.print_and_save(model_name, f'Y1_train shape: {Y1_train.shape}')
  f1_util.print_and_save(model_name, f'Y2_train shape: {Y2_train.shape}')
  f1_util.print_and_save(model_name, f'X_test shape: {X_test.shape}')
  f1_util.print_and_save(model_name, f'Y1_test shape: {Y1_test.shape}')
  f1_util.print_and_save(model_name, f'Y2_test shape: {Y2_test.shape}')

  # Train model
  history = None

  trained_model = None
  try:
    # Set batch size, epochs
    batch_size = 32
    epochs = 250

    # Train regression model without air because air concentration is always 0
    air_num = f0_def.GASES['Air']['num']
    mask_no_air_train = (Y1_train != air_num)
    mask_no_air_test = (Y1_test != air_num)
    X_train_no_air = X_train[mask_no_air_train]
    Y1_train_no_air = Y1_train[mask_no_air_train]
    Y2_train_no_air = Y2_train[mask_no_air_train]
    X_test_no_air = X_test[mask_no_air_test]
    Y1_test_no_air = Y1_test[mask_no_air_test]
    Y2_test_no_air = Y2_test[mask_no_air_test]

    # Train model
    if model_name == f0_def.MODEL_NAME_CLASS:  # ----------------------->
      # Create callbacks
      callbacks, checkpoint_filepath = get_callbacks_class(
        model_name, s_idx=s_idx, patience=20)
      # Train model
      history = model.fit(
        X_train, Y1_train, validation_data=(X_test, Y1_test),
        batch_size=batch_size, epochs=epochs, callbacks=callbacks, verbose=0)
      model.load_weights(checkpoint_filepath)

    elif model_name == f0_def.MODEL_NAME_MULTI:  # --------------------->
      # Create callbacks
      callbacks, checkpoint_filepath = get_callbacks_multi(
        model_name, s_idx=s_idx, patience=20)
      # Train model
      history = model.fit(
        X_train_no_air, [Y1_train_no_air, Y2_train_no_air],
        validation_data=(X_test_no_air, [Y1_test_no_air, Y2_test_no_air]),
        batch_size=batch_size, epochs=epochs, callbacks=callbacks, verbose=0)
      model.load_weights(checkpoint_filepath)

    elif model_name in [f0_def.MODEL_NAME_KNN,
                        f0_def.MODEL_NAME_LSVM,
                        f0_def.MODEL_NAME_KSVM,
                        f0_def.MODEL_NAME_LDA,
                        f0_def.MODEL_NAME_MLP,
                        f0_def.MODEL_NAME_RF,
                        f0_def.MODEL_NAME_DT,
                        f0_def.MODEL_NAME_GNB,
                        f0_def.MODEL_NAME_QDA,
                        f0_def.MODEL_NAME_GB]:  # ---------------------->
      X_train = X_train.reshape(X_train.shape[0], -1)
      if f0_def.USE_PCA:
        X_train = f1_util.train_pca(X_train, s_idx)
      model.fit(X_train, Y1_train)
      history = None

    elif model_name == f0_def.MODEL_NAME_LR:  # ------------------------>
      X_train = X_train.reshape(X_train.shape[0], -1)
      if f0_def.USE_PCA:
        X_train = f1_util.train_pca(X_train, s_idx)
      # Train models for gases excluding air
      models = []
      for gas in f0_def.GASES:
        if gas == 'Air':
          continue
        gas_num = f0_def.GASES[gas]['num']
        gas_mask = (Y1_train == gas_num)
        gas_X_train = X_train[gas_mask]
        gas_Y2_train = Y2_train[gas_mask]
        md = copy.deepcopy(model)
        md.fit(gas_X_train, gas_Y2_train)
        models.append(md)
      model = models
      history = None

    else:  # ------------------------------------------------------------------>
      history = None
      raise ValueError(model_name, 'Invalid model name')

    # Save model
    if model_name in [f0_def.MODEL_NAME_CLASS,
                      f0_def.MODEL_NAME_MULTI]:  # --------------------->
      model.save(model_file)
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
                        f0_def.MODEL_NAME_LR]:  # ---------------------->
      joblib.dump(model, model_file)
    else:  # ------------------------------------------------------------------>
      raise ValueError(model_name, 'Invalid model name')

    # Save history
    if history is not None:
      f1_util.save_train_hist(history, history_file)
    trained_model = model
  except tf.errors.InvalidArgumentError as e:
    f1_util.print_and_save(model_name,
                           f'Error during training: {e}. Continuing with the next step...')
    trained_model = None
  except Exception as e:
    f1_util.print_and_save(model_name,
                           f'Unexpected error: {e}. Continuing with the next step...')
    trained_model = None

  return trained_model


def train_ksplits(model_name, k, eps, loss_weights):
  model = None
  # Create splits
  ksplits = f3_preproc.create_ksplits()

  res = True
  for s_idx, f_data in enumerate(ksplits, start=1):
    f2_draw.draw_and_save_line(model_name, f' Train split {s_idx} ', '',
                               '-', '>')
    for gas in f0_def.GASES:
      f1_util.print_and_save(
        model_name, f'{gas:<7} - Train: {f_data[gas]['train']}. Test: {f_data[gas]['test']}')

    # Load dataset
    fn_dataset = f1_util.get_fname_dataset(s_idx)
    X_train, Y1_train, Y2_train, X_test, Y1_test, Y2_test = f3_preproc.load_dataset(
        fn_dataset)

    # Preprocess data
    nt_plot_data = False
    sel_samples = range(3 * 11, 4 * 11, 11)
    if nt_plot_data:
      f2_draw.plot_samples_sel(X_train, sel_samples, 'Oringinal train data')
    X_train, X_test, m, st = f3_preproc.standard_norm(X_train, X_test)
    if nt_plot_data:
      f2_draw.plot_samples_sel(X_train, sel_samples, 'Normalized train data')

    # Set random seeds before shuffling data and creating model to make sure
    # that models are trained in the same way
    f1_util.set_random_seeds()

    # Shuffle data
    X_train, Y1_train, Y2_train = shuffle(
      X_train, Y1_train, Y2_train)

    # Load base model
    trained_base_model = None
    if model_name == f0_def.MODEL_NAME_MULTI:
      trained_base_model = models.load_model(
        f1_util.get_fname_model(f0_def.MODEL_NAME_CLASS, s_idx))
      if trained_base_model is None:
        raise ValueError('Failed to load base model')

    # Create model
    model = create_model(model_name=model_name, X_train_shape=X_train.shape,
                         trained_base_model=trained_base_model)
    # Calculate the number of parameters, FLOPs, MACs of one model only
    if s_idx == 1:
      fn_params_flops_macs = f1_util.get_fname_model_metrics(
          model_name)
      params, flops, macs = f1_util.cal_model_metrics(model)
      f1_util.save_to_csv(fn_params_flops_macs, line=[
                          'params', 'flops (MFLOPs)', 'macs (MMACs)'], create_new=True)
      f1_util.save_to_csv(fn_params_flops_macs, [
                          params, flops / 1e6, macs / 1e6])

    # Compile model
    model = compile_model(model_name=model_name, model=model,
                          k=k, eps=eps, loss_weights=loss_weights)
    # Train model
    trained_model = train_model(model_name=model_name, model=model,
                                s_idx=s_idx,
                                X_train=X_train, Y1_train=Y1_train, Y2_train=Y2_train,
                                X_test=X_test, Y1_test=Y1_test, Y2_test=Y2_test)
    if trained_model is None:
      res = False
      break

    f2_draw.draw_and_save_line(model_name, '', '<', '-', '')

  return res
