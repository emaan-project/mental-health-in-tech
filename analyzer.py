import pandas as pd


class Analyzer:

    def __init__(self, data):
        self.data = data

    def descriptive_statistics(self):
        return self.data.describe(include="all")

    def missing_values(self):
        return self.data.isnull().sum()

    def correlation_analysis(self):
        numeric_data = self.data.select_dtypes(include="number")
        return numeric_data.corr()