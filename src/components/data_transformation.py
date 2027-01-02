from utils.exception import CustomException
from utils.logger import logging
from config.configuration import DataTransformationConfig,ProcessedDataConfig
from utils.utility import store_obj,load_data

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer

import os
from typing import List
class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()
        self.processed_data_path = ProcessedDataConfig()

    def data_transformation(self,numeric_features:List[str],cat_features:List[str]) -> ColumnTransformer:
        try:
            numeric_pipe = Pipeline([
                        ('impute with median',SimpleImputer(strategy='median')),
                        ('Standard scaler',StandardScaler())
                    ])
            
            categorical_pipe = Pipeline([
                        ('impute with mode',SimpleImputer(strategy='most_frequent')),
                        ('OHE',OneHotEncoder(drop='first',sparse_output=False,handle_unknown='ignore'))
                    ])
            
            preprocessor = ColumnTransformer([
                        ('numeric_pipe',numeric_pipe,numeric_features),
                        ('categorical_pipe',categorical_pipe,cat_features)
                    ])
            logging.info('preprocesssor creation complete')
            return preprocessor
        except Exception as e:
            raise CustomException(e)

    def initiate_data_transformation(self,train_path:str,test_path:str):

        try:
            train = load_data(train_path)
            test = load_data(test_path)

            X_train = train.drop(['math score'],axis=1)
            y_train = train['math score'].to_numpy()

            X_test = test.drop(['math score'],axis=1)
            y_test = test['math score'].to_numpy()

            numeric_features = list(X_train.select_dtypes(include=['number']).columns)
            cat_features = list(X_train.select_dtypes(exclude=['number']).columns)

            preprocessor = self.data_transformation(numeric_features=numeric_features,cat_features=cat_features)

            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)

            # train_transformed = np.c_[X_train_transformed,y_train]
            # test_transformed = np.c_[X_test_transformed,y_test]
            store_obj(obj=preprocessor,path=self.data_transformation_config.preprocessor_obj_path)
            
            store_obj(obj=X_train_transformed,path=self.processed_data_path.X_train_path,save_method=np.save,reverse_args=True)
            store_obj(obj=y_train,path=self.processed_data_path.y_train_path,save_method=np.save,reverse_args=True)
            store_obj(obj=X_test_transformed,path=self.processed_data_path.X_test_path,save_method=np.save,reverse_args=True)
            store_obj(obj=y_test,path=self.processed_data_path.y_test_path,save_method=np.save,reverse_args=True)

            logging.info('data transformation complete')

            return (
                self.processed_data_path.X_train_path,
                self.processed_data_path.y_train_path,
                self.processed_data_path.X_test_path,
                self.processed_data_path.y_test_path
            )
        except Exception as e:
            raise CustomException(e)
        