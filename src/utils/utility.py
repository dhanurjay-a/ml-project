import os
from typing import Any, Callable
from sklearn.metrics import r2_score
from utils.exception import CustomException
from utils.logger import logging
import joblib

from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np
import mlflow

def store_obj(obj, path, save_method=joblib.dump, reverse_args=False):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if reverse_args:
            save_method(path, obj)
        else:
            save_method(obj, path)

        logging.info(f'Object stored at {path}')

    except Exception as e:
        raise CustomException(e)

def load_data(path: str,load_method=pd.read_csv,) -> Any:
    try:
        logging.info(f"Loading data from {path}")

        df = load_method(path)

        logging.info(f"Data loaded successfully from {path}")

        return df

    except Exception as e:
        raise CustomException(e)


def evaluate_models(X_train:np.ndarray, y_train:np.ndarray,X_test:np.ndarray,y_test:np.ndarray,models:dict,param:dict) -> dict:
    try:
        logging.info('')
        report = {}

        for name,model in models.items():
            mlflow.set_experiment(name)

            with mlflow.start_run():
                parms = param[name]

                gs = GridSearchCV(estimator=model,param_grid=parms,cv=3)
                gs.fit(X_train,y_train)

                model = gs.best_estimator_
                best_parm = gs.best_params_

                y_train_pred = model.predict(X_train)
                
                y_test_pred = model.predict(X_test)
                
                train_model_score = r2_score(y_train, y_train_pred)
                
                test_model_score = r2_score(y_test, y_test_pred)

                report[name] = test_model_score

                mlflow.log_metrics({
                    "r2_score_train": train_model_score,
                    "r2_score_cv": gs.best_score_,
                    "r2_score_test": test_model_score,
                })
                mlflow.log_params(best_parm)

                mlflow.set_tags({
                    'author':'dhanurjaya malik',
                    'experiment':f'{name}'
                             })

            

        return report
    except Exception as e:
        raise CustomException(e)

