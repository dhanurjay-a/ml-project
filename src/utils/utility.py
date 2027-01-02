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
import mlflow.sklearn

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


# X_test:np.ndarray,y_test:np.ndarray

def train_models(X_train:np.ndarray, y_train:np.ndarray,models:dict,param:dict) -> dict:
    try:
        logging.info('starting the training')
        best_estimators = {}

        for name,model in models.items():
            mlflow.set_experiment(name)

            with mlflow.start_run() as parent:
                parms = param[name]

                gs = GridSearchCV(estimator=model,param_grid=parms,cv=3,scoring='r2',n_jobs=-1,refit=True)
                gs.fit(X_train,y_train)

                for i in range(len(gs.cv_results_['params'])):
                    with mlflow.start_run(nested=True) as child:

                        # Log the dictionary of hyperparameters for this run
                        mlflow.log_params(gs.cv_results_['params'][i])

                        # Log the summary test score and timing metrics
                        mlflow.log_metrics({
                            "mean_test_score": gs.cv_results_['mean_test_score'][i],
                            "std_test_score": gs.cv_results_['std_test_score'][i],
                            "rank_test_score": int(gs.cv_results_['rank_test_score'][i]),
                            "mean_fit_time": gs.cv_results_['mean_fit_time'][i],
                        })

                best_model = gs.best_estimator_
                best_parm = gs.best_params_

                y_pred = best_model.predict(X_train)
                train_model_score = r2_score(y_true=y_train,y_pred=y_pred)
                

                best_estimators[name] = best_model

                mlflow.log_metrics({
                    "r2_score_train": train_model_score,
                    "r2_score_cv": gs.best_score_,
                    
                })
                mlflow.log_params(best_parm)

                mlflow.sklearn.log_model(sk_model=best_model,name=name) # type: ignore

                mlflow.set_tags({
                    'author':'dhanurjaya malik',
                    'experiment':f'{name}'
                             })

            

        return best_estimators
    except Exception as e:
        raise CustomException(e)

