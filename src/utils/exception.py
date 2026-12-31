import sys
from utils.logger import logging

def error_message_detail(error):
    error_type, error_value, traceback = sys.exc_info()
    if traceback is not None:
        file_name = traceback.tb_frame.f_code.co_filename
        line_no = traceback.tb_lineno
        error_message = f"Error occurred in python script name [{file_name}] line number [{line_no}] error message [{error}]"
        return error_message
    return f"Error occurred: [{error}]"

class CustomException(Exception):

    def __init__(self,error):
        super().__init__(error)
        self.error = error_message_detail(error)
        logging.error(self.error)

    def __str__(self):

        return self.error