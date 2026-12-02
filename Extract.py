#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 21 15:31:09 2026

@author: asandhir
"""

import pandas as pd

class Extract:
    
    def __init__(self, featuresPath, labelsPath):
        self.featuresPath = featuresPath
        self.labelsPath = labelsPath
        self.features = pd.read_csv(self.featuresPath)
        self.labels = pd.read_csv(self.labelsPath)
        self.labeledData, self.unlabeledData = self.mergeFeaturesAndLabels()
        self.labeledData = self.categorizeTypes(self.labeledData)
        self.labeledData = self.dropColumns(self.labeledData)
        self.unlabeledData = self.categorizeTypes(self.unlabeledData)
        self.unlabeledData = self.dropColumns(self.unlabeledData, columnsToDrop = ['adshex', 'class'])
    
    def mergeFeaturesAndLabels(self):
        mergedData = self.features.merge(self.labels, on = 'adshex', how = 'outer')
        labeledData = mergedData[mergedData['class'].notna()]
        unlabeledData = mergedData[mergedData['class'].isna()]
        
        return labeledData, unlabeledData
        
    def categorizeTypes(self, data):
        data['type'] = data['type'].astype('category').cat.codes
        
        return data
    
    def dropColumns(self, data, columnsToDrop = ['adshex']):
        data.drop(columnsToDrop, axis = 1, inplace = True)
        
        return data

    def exportToCSV(self):
        self.unlabeledData.to_csv('extract_unlabled_data.csv')        
        self.labeledData.to_csv('extract_labled_data.csv')