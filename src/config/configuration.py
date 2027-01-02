
import os
from dataclasses import dataclass

@dataclass
class DataIngestionConfig:

    train_data_path:str = os.path.join('artifacts','train.csv')
    test_data_path:str = os.path.join('artifacts','test.csv')
    data_path:str = os.path.join('artifacts','data.csv')


@dataclass
class DataTransformationConfig:

    preprocessor_obj_path:str = os.path.join('artifacts','preprocessor.pkl')

   
@dataclass
class ProcessedDataConfig:

    X_train_path: str = os.path.join(
        "artifacts", "processed", "X_train.npy"
    )

    X_test_path: str = os.path.join(
        "artifacts", "processed", "X_test.npy"
    )

    y_train_path: str = os.path.join(
        "artifacts", "processed", "y_train.npy"
    )

    y_test_path: str = os.path.join(
        "artifacts", "processed", "y_test.npy"
    )


@dataclass
class ModelTrainerConfig:

    trained_model_file_path: str = os.path.join("artifacts","trained_models.pkl")

    best_model_file_path: str = os.path.join("artifacts", "winner_model.pkl")