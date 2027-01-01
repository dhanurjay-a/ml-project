import os
from typing import Any, Callable
from utils.exception import CustomException
from utils.logger import logging
import joblib

import pandas as pd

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