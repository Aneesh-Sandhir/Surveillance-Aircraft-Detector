#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 22:43:40 2026

@author: asandhir
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn import preprocessing

class Transform:
    def __init__(self, planeFeatures: pd.DataFrame, 
                 labeledData: pd.DataFrame):
        self.testSet, self.trainSet = self.splitData(planeFeatures)
        self.valSet = labeledData
        self.valSetLabels, self.valSet = self.splitLabelsFromFeatures(self.valSet)
        self.scaler = preprocessing.MinMaxScaler()
        self.trainSet = self.scaler.fit_transform(self.trainSet.values)
        self.valSet = self.scaler.transform(self.valSet.values)
        self.testSet = self.scaler.transform(self.testSet.values)
    
    def splitData(self, data, proportion = .1):
        split0, split1 = train_test_split(data,test_size=proportion,
                                          random_state=57)
        
        return split0, split1
    
    def splitLabelsFromFeatures(self, data):
        labels = data['class'].to_numpy()
        features = data.drop(columns = ['class'])
        
        return labels, features
        
    def scaleValues(self, data):
        scaledDataFrame = self.scaler.fit_transform(data.values)
        
        return scaledDataFrame
        
    