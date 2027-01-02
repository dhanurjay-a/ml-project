
import os
import numpy as np
import joblib
import mlflow

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from utils.exception import CustomException
from utils.logger import logging
from utils.utility import load_data, store_obj

from config.configuration import (
    ModelTrainerConfig,
    ProcessedDataConfig
)


class ModelEvaluation:

    def __init__(self):

        self.model_trainer_config = ModelTrainerConfig()
        self.processed_data_config = ProcessedDataConfig()

    def initiate_model_evaluation(self):

        try:
            logging.info("Starting model evaluation")

            # 1. Load test datasets
            x_test = load_data(
                path=self.processed_data_config.X_test_path,
                load_method=np.load
            )

            y_test = load_data(
                path=self.processed_data_config.y_test_path,
                load_method=np.load
            )

            # 2. Load all trained models
            trained_models = load_data(
                path=self.model_trainer_config.trained_model_file_path,
                load_method=joblib.load
            )

            if not trained_models:
                raise ValueError("No trained models found")

            evaluation_report = {}

            mlflow.set_experiment("StudentsPerformance_Evaluation")

            # 3. Evaluate every trained model
            for name, model in trained_models.items():

                logging.info(f"Evaluating {name}")

                y_pred = model.predict(x_test)

                # 4. Calculate evaluation metrics
                r2 = r2_score(y_test, y_pred)

                mae = mean_absolute_error(y_test, y_pred)

                rmse = np.sqrt(
                    mean_squared_error(y_test, y_pred)
                )

                metrics = {
                    "r2_score": float(r2),
                    "mae": float(mae),
                    "rmse": float(rmse)
                }

                evaluation_report[name] = metrics

                # 5. Log evaluation results to MLflow
                

                with mlflow.start_run(
                    run_name=f"{name}_evaluation"
                ):

                    mlflow.log_metrics(metrics)

                    mlflow.set_tags({
                        "model_name": name,
                        "run_type": "model_evaluation",
                        "author": "dhanurjaya malik"
                    })

                logging.info(
                    f"{name} evaluation completed: {metrics}"
                )

            # 6. Select best model based on R2
            best_model_name = max(
                evaluation_report,
                key=lambda name: evaluation_report[name]["r2_score"]
            )

            best_model = trained_models[best_model_name]

            best_model_score = evaluation_report[best_model_name]["r2_score"]

            logging.info(f"Best model: {best_model_name}")
            logging.info(f"Best model R2: {best_model_score}")

            print(f"Best model: {best_model_name}")
            print(f"Best model R2: {best_model_score}")

            # 7. Save the selected model
            store_obj(
                obj=best_model,
                path=self.model_trainer_config.best_model_file_path
            )

            logging.info("Model evaluation completed successfully")

            return best_model_name, evaluation_report

        except Exception as e:
            raise CustomException(e)
