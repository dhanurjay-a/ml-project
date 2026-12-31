import os
from utils.exception import CustomException
from utils.logger import logging
import joblib

import pandas as pd

def store_obj(obj, path: str):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)

        joblib.dump(obj, path)
        logging.info(f'Object stored at {path}')

    except Exception as e:
        raise CustomException(e)


def load_data(path: str,load_method=pd.read_csv,) -> pd.DataFrame:
    try:
        logging.info(f"Loading data from {path}")

        df = load_method(path)

        logging.info(f"Data loaded successfully: {df.shape}")

        return df

    except Exception as e:
        raise CustomException(e)