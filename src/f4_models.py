from tensorflow.keras.layers import Layer
from tensorflow.keras import layers, models, regularizers

import f0_def


def create_model_class(input_shape=(115, 8), num_classes=9):
  prefix = f0_def.MODEL_NAME_CLASS + '_'
  input_layer = layers.Input(shape=input_shape)

  # CNN Feature Extraction
  FILTERS = 20
  KERNEL_SIZE = 3
  POOL_SIZE = 2
  REGULARIZER = regularizers.l2(1e-3)

  x = layers.Conv1D(filters=FILTERS, kernel_size=KERNEL_SIZE,
                    kernel_regularizer=REGULARIZER,
                    kernel_initializer='he_normal',
                    padding='same', name=prefix + 'conv1')(input_layer)
  x = layers.SpatialDropout1D(0.3, name=prefix + 'do1')(x)
  x = layers.BatchNormalization(name=prefix + 'bn1')(x)
  x = layers.ReLU(name=prefix + 'relu1')(x)
  x = layers.MaxPooling1D(pool_size=POOL_SIZE, name=prefix + 'pool1')(x)

  x = layers.Conv1D(filters=2 * FILTERS, kernel_size=KERNEL_SIZE,
                    kernel_regularizer=REGULARIZER,
                    kernel_initializer='he_normal',
                    padding='same', name=prefix + 'conv2')(x)
  x = layers.SpatialDropout1D(0.2, name=prefix + 'do2')(x)
  x = layers.BatchNormalization(name=prefix + 'bn2')(x)
  x = layers.ReLU(name=prefix + 'relu2')(x)
  x = layers.MaxPooling1D(pool_size=POOL_SIZE, name=prefix + 'pool2')(x)

  x = layers.Flatten(name=prefix + 'flatten')(x)

  # Fully Connected Layers
  FC = 32
  x = layers.Dense(FC, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense1')(x)
  x = layers.Dropout(0.3, name=prefix + 'do3')(x)

  output_layer = layers.Dense(num_classes, activation='softmax',
                              name=f0_def.MODEL_MULTI_OUT_CLASS)(x)

  model = models.Model(input_layer, output_layer)

  return model


def alt_extract_feat(input_layer, prefix):
  FILTERS = 24
  KERNEL_SIZE = 3
  POOL_SIZE = 2
  REGULARIZER = regularizers.l2(1e-4)

  x = layers.Conv1D(filters=FILTERS, kernel_size=KERNEL_SIZE,
                    kernel_regularizer=REGULARIZER,
                    kernel_initializer='he_normal',
                    padding='same', name=prefix + 'conv1')(input_layer)
  x = layers.SpatialDropout1D(0.2, name=prefix + 'do1')(x)
  x = layers.BatchNormalization(name=prefix + 'bn1')(x)
  x = layers.ReLU(name=prefix + 'relu1')(x)
  x = layers.MaxPooling1D(pool_size=POOL_SIZE, name=prefix + 'pool1')(x)

  x = layers.Conv1D(filters=2 * FILTERS, kernel_size=KERNEL_SIZE,
                    kernel_regularizer=REGULARIZER,
                    kernel_initializer='he_normal',
                    padding='same', name=prefix + 'conv2')(x)
  x = layers.SpatialDropout1D(0.2, name=prefix + 'do2')(x)
  x = layers.BatchNormalization(name=prefix + 'bn2')(x)
  x = layers.ReLU(name=prefix + 'relu2')(x)
  x = layers.MaxPooling1D(pool_size=POOL_SIZE, name=prefix + 'pool2')(x)

  x = layers.Flatten(name=prefix + 'flatten')(x)

  return x


def alt_extract_class_output(feat, num_classes, prefix):
  FC = 64
  REGULARIZER = regularizers.l2(1e-3)
  x = layers.Dense(FC, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense1')(feat)
  x = layers.Dropout(0.3, name=prefix + 'do1')(x)
  x = layers.Dense(FC // 2, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense2')(feat)
  x = layers.Dropout(0.2, name=prefix + 'do2')(x)

  x = layers.Dense(num_classes, activation='softmax',
                   name=f0_def.MODEL_MULTI_OUT_CLASS)(x)

  return x


def alt_extract_reg_output(feat, prefix):
  FC = 128
  REGULARIZER = regularizers.l1(1e-4)
  x = layers.Dense(FC, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense1')(feat)
  x = layers.Dense(FC // 2, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense2')(x)
  x = layers.Dropout(0.2, name=prefix + 'do2')(x)
  x = layers.Dense(1, activation='linear',
                   name=f0_def.MODEL_MULTI_OUT_REG)(x)
  return x


def extract_reg_feat(input_layer, prefix):
  FILTERS = 16
  KERNEL_SIZE = 3
  POOL_SIZE = 2
  REGULARIZER = regularizers.l2(1e-4)

  x = layers.Conv1D(filters=FILTERS, kernel_size=KERNEL_SIZE,
                    kernel_regularizer=REGULARIZER,
                    kernel_initializer='he_normal',
                    padding='same', name=prefix + 'conv1')(input_layer)
  x = layers.ReLU(name=prefix + 'relu1')(x)
  x = layers.MaxPooling1D(pool_size=POOL_SIZE, name=prefix + 'pool1')(x)

  x = layers.Conv1D(filters=2 * FILTERS, kernel_size=KERNEL_SIZE,
                    kernel_regularizer=REGULARIZER,
                    kernel_initializer='he_normal',
                    padding='same', name=prefix + 'conv2')(x)
  x = layers.ReLU(name=prefix + 'relu2')(x)
  x = layers.MaxPooling1D(pool_size=POOL_SIZE, name=prefix + 'pool2')(x)

  x = layers.Flatten(name=prefix + 'flatten')(x)
  return x


def apply_gas_attn(ft_reg, output_class, prefix):
  FC_SEL = 32
  FC_ATTN = ft_reg.shape[-1]
  gas_sel = layers.Dense(FC_SEL, activation='relu',
                         kernel_initializer='he_normal',
                         name=prefix + 'dense1')(output_class)
  gas_sel = layers.Dense(FC_SEL // 2, activation='relu',
                         kernel_initializer='he_normal',
                         name=prefix + 'dense2')(gas_sel)
  gas_sel = layers.Dropout(0.3, name=prefix + 'do2')(gas_sel)

  gas_attn = layers.Dense(FC_ATTN, activation='softmax',
                          kernel_initializer='he_normal',
                          name=prefix + 'dense3')(gas_sel)
  x = layers.Multiply(name=prefix + 'multiply')([ft_reg, gas_attn])
  return x


def extract_reg_output(ft_reg, prefix):
  FC = 128
  REGULARIZER = regularizers.l1(1e-4)
  x = layers.Dense(FC, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense1')(ft_reg)
  x = layers.Dense(FC // 2, activation='relu',
                   kernel_regularizer=REGULARIZER,
                   kernel_initializer='he_normal',
                   name=prefix + 'dense2')(x)
  x = layers.Dropout(0.2, name=prefix + 'do2')(x)
  x = layers.Dense(1, activation='linear',
                   name=f0_def.MODEL_MULTI_OUT_REG)(x)
  return x


if f0_def.MODEL_MULTI_SOL_SEL == f0_def.MODEL_MULTI_SOL_SHARED:
  def create_model_multi(trained_base_model=None, input_shape=(115, 8), num_classes=9):
    prefix = f0_def.MODEL_NAME_MULTI + '_'
    input_layer = layers.Input(shape=input_shape)

    shared_feat = alt_extract_feat(input_layer, prefix + 'ext_')

    output_class = alt_extract_class_output(
      shared_feat, num_classes, prefix + 'class_')
    output_reg = alt_extract_reg_output(shared_feat, prefix + 'reg_')

    model = models.Model(inputs=input_layer, outputs=[output_class, output_reg])
    return model


elif f0_def.MODEL_MULTI_SOL_SEL == f0_def.MODEL_MULTI_SOL_CONCAT:
  def create_model_multi(trained_base_model=None, input_shape=(115, 8), num_classes=9):
    prefix = f0_def.MODEL_NAME_MULTI + '_'
    input_layer = layers.Input(shape=input_shape)

    class_feat = alt_extract_feat(input_layer, prefix + 'ext_class_')
    reg_feat = alt_extract_feat(input_layer, prefix + 'ext_reg_')
    reg_feat = layers.Concatenate(
      name=prefix + 'concat')([class_feat, reg_feat])

    output_class = alt_extract_class_output(
      class_feat, num_classes, prefix + 'class_')
    output_reg = alt_extract_reg_output(reg_feat, prefix + 'reg_')

    model = models.Model(inputs=input_layer, outputs=[output_class, output_reg])
    return model


elif f0_def.MODEL_MULTI_SOL_SEL == f0_def.MODEL_MULTI_SOL_ATTN:
  def create_model_multi(trained_base_model=None, input_shape=(115, 8), num_classes=9):
    prefix = f0_def.MODEL_NAME_REG + '_'

    # Input (Reused)
    input_layer = trained_base_model.input

    # Classification Head (Reused)
    output_class = trained_base_model.output

    # Regression Head (New)
    ft_reg = extract_reg_feat(input_layer, prefix + 'ext_')
    ft_reg = apply_gas_attn(ft_reg, output_class, prefix + 'attn_')
    output_reg = extract_reg_output(ft_reg, prefix + 'out_')

    model = models.Model(inputs=input_layer, outputs=[output_class, output_reg])

    # Set weights and freeze layers of base model
    class_layers = {layer.name: layer for layer in trained_base_model.layers}
    for layer in model.layers:
      if layer.name in class_layers:
        layer.set_weights(class_layers[layer.name].get_weights())
        layer.trainable = False

    return model

else:
  raise NotImplementedError
