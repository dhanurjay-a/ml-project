import os 
from utils.exception import CustomException
from utils.logger import logging
from utils.utility import load_data,store_obj,train_models

import numpy as np

from config.configuration import ModelTrainerConfig,ProcessedDataConfig

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.metrics import r2_score

from xgboost import XGBRegressor


class ModelTrainer:
    def __init__(self):

        self.model_trainer_config = ModelTrainerConfig()
        self.processed_data_config = ProcessedDataConfig()

    def initiate_model_trainer(self):

        try:
            logging.info('initiating model training')
            
            x_train = load_data(path=self.processed_data_config.X_train_path,load_method=np.load)
            y_train = load_data(path=self.processed_data_config.y_train_path,load_method=np.load)
            
            # x_test = load_data(path=self.processed_data_config.X_test_path,load_method=np.load)
            # y_test = load_data(path=self.processed_data_config.y_test_path,load_method=np.load)
            
            models = {
                                    "Random Forest": RandomForestRegressor(),
                                    "Gradient Boosting": GradientBoostingRegressor(),
                                    "Linear Regression": LinearRegression(),
                                    "Ridge Regression":Ridge(),
                                    "XGBRegressor": XGBRegressor(),
                                    "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                                    "AdaBoost Regressor": AdaBoostRegressor(),
                                }
            
            
            params={
                                    "Random Forest":{
                                        # 'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
                                     
                                        # 'max_features':['sqrt','log2',None],
                                        'n_estimators': [8,16,32,64,128,256]
                                    },
                                    "Gradient Boosting":{
                                        # 'loss':['squared_error', 'huber', 'absolute_error', 'quantile'],
                                        'learning_rate':[.1,.01,.05,.001],
                                        'subsample':[0.6,0.7,0.75,0.8,0.85,0.9],
                                        # 'criterion':['squared_error', 'friedman_mse'],
                                        # 'max_features':['auto','sqrt','log2'],
                                        'n_estimators': [8,16,32,64,128,256]
                                    },
                                    "Linear Regression":{},
                                    "Ridge Regression":{'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]},
                                    "XGBRegressor":{
                                        'learning_rate':[.1,.01,.05,.001],
                                        'n_estimators': [8,16,32,64,128,256]
                                    },
                                    "CatBoosting Regressor":{
                                        'depth': [6,8,10],
                                        'learning_rate': [0.01, 0.05, 0.1],
                                        'iterations': [30, 50, 100]
                                    },
                                    "AdaBoost Regressor":{
                                        'learning_rate':[.1,.01,0.5,.001],
                                        # 'loss':['linear','square','exponential'],
                                        'n_estimators': [8,16,32,64,128,256]
                                    }
                                    
                                }
            
            trained_models:dict=train_models(X_train=x_train,y_train=y_train,models=models,param=params)
            
            # best_model_score = max(sorted(model_report.values(),key=lambda tup:tup[1]),key=lambda tup:tup[1])
            # best_model_name = list(model_report.keys())[
            #                         list(model_report.values()).index(best_model_score)
            #                     ]
            # best_model = best_model_score[0]
            
            store_obj(obj=trained_models,path=self.model_trainer_config.trained_model_file_path)
            
            
        except Exception as e:
             raise CustomException(e)
