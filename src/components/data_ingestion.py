import os
import sys
from utils.logger import logging
from utils.exception import CustomException
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from config.configuration import DataIngestionConfig


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self,read_metod=pd.read_csv,data_link='notebook/data/StudentsPerformance.csv',test_threshold=0.2):
        logging.debug('initiating data ingestion')
        try:
            df = read_metod(data_link)
            logging.info('reading data from the source')

            os.makedirs(os.path.dirname(self.ingestion_config.data_path),exist_ok=True)

            train_set ,test_set = train_test_split(df,test_size=test_threshold,random_state=42)

            df.to_csv(self.ingestion_config.data_path,index=False,header=True)
            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True) 

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise CustomException(e)


if __name__ == '__main__':
    obj = DataIngestion()
    obj.initiate_data_ingestion()