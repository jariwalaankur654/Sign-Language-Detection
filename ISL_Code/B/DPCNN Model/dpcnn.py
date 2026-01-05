# Code/DPCNN Model/dpcnn.py
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, Add, BatchNormalization, AveragePooling2D, MaxPooling2D, Flatten, Dense, AlphaDropout

class TwoPathModel:
    def __init__(self, input_shape):
        self.input_shape = input_shape
        self.model = self._build_model()

    def _primary_path(self, input_tensor):
        x = Conv2D(16, (3, 3), activation='relu')(input_tensor)
        x = BatchNormalization()(x)
        x = AveragePooling2D((2, 2))(x)
        
        x = Conv2D(32, (3, 3), activation='relu')(x)
        x = BatchNormalization()(x)
        x = AveragePooling2D((2, 2))(x)
        
        x = Conv2D(32, (3, 3), activation='relu')(x)
        x = BatchNormalization()(x)
        x = AveragePooling2D((2, 2))(x)
        
        x = Conv2D(16, (3, 3), activation='relu')(x)
        x = BatchNormalization()(x)
        x = AveragePooling2D((2, 2))(x)
        
        return x

    def _auxiliary_path(self, input_tensor):
        x = Conv2D(16, (3, 3), activation='relu')(input_tensor)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(32, (3, 3), activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(32, (3, 3), activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Conv2D(16, (3, 3), activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D((2, 2))(x)
        
        return x

    def _build_model(self):
        inputs = Input(shape=self.input_shape)
        
        primary_output = self._primary_path(inputs)
        auxiliary_output = self._auxiliary_path(inputs)
        
        # Subtract auxiliary output from primary output
        subtracted_output = Add()([primary_output, -auxiliary_output])
        
        # Flatten and dense layers
        x = Flatten()(subtracted_output)
        x = Dense(128, activation='relu')(x)
        x = AlphaDropout(0.5)(x)
        outputs = Dense(10, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model

    def compile_model(self, loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']):
        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

    def summary(self):
        return self.model.summary()