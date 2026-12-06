import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class BaseProcessor:
    """Parent class: holds the shared dataframe and logger."""

    def __init__(self, df):
        self.df = df.copy()
        self.logger = logging.getLogger(self.__class__.__name__)
