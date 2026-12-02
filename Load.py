#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 31 22:54:32 2026

@author: asandhir
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import trange

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class Autoencoder(nn.Module):
    def __init__(self, input_dimension: int):
        super(Autoencoder, self).__init__()
        encoding_dimension = input_dimension//2

        # Encoder
        self.encoderlayer1 = nn.Linear(input_dimension, encoding_dimension)
        self.encoderlayer2 = nn.Linear(encoding_dimension, encoding_dimension//2)

        # Decoder
        self.decoderlayer1 = nn.Linear(encoding_dimension//2, encoding_dimension)
        self.decoderlayer2 = nn.Linear(encoding_dimension, input_dimension)

        # Activations
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        # L1 regularization factor
        self.l1_lamda = 1e-4
    
    def forward(self, x):
        # Encoding
        x = self.tanh(self.encoderlayer1(x))
        x = self.relu(self.encoderlayer2(x))

        # Decoding
        x = self.tanh(self.decoderlayer1(x))
        decoded = self.relu(self.decoderlayer2(x))

        return decoded

    def l1_activity_regularization(self, x):
        act = self.tanh(self.encoderlayer1(x))
        return self.l1_lamda * torch.mean(torch.abs(act))
    
class Load:
    def __init__(self, trainSplit: pd.DataFrame, testSplit: pd.DataFrame,
                 testSplitLabels: pd.DataFrame,lossFunction = nn.MSELoss(), 
                 epochs = 100, batchSize = 50, betas = [.5, 1, 4], 
                 outputDir = 'weights'):
    
        self.epochs = epochs
        self.batchSize = batchSize
        self.betas = betas
    
        self.model = Autoencoder(trainSplit.shape[1])
        self.criterion = lossFunction
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr = 1e-3)
        
        self.trainSplit = trainSplit
        self.testSplit = testSplit
        self.testSplitLabels = testSplitLabels
        
        self.trainTensor = torch.tensor(self.trainSplit, dtype=torch.float32)
        self.trainDataset = TensorDataset(self.trainTensor)
        self.trainLoader = DataLoader(self.trainDataset, self.batchSize)
        
        self.trainingLosses = torch.zeros(self.epochs)
        self.performanceMetrics = ['Accuracy', 'F0.5', 'F1', 'F4']
        self.performanceCurves = {metric:pd.DataFrame() for metric in self.performanceMetrics}
        self.classificationPerformanceByEpoch = torch.zeros((len(self.performanceMetrics), self.epochs))
        self.peakPerformance = torch.zeros(len(self.performanceMetrics))
        
        self.weightsDir = Path(outputDir)
        self.weightsDir.mkdir(parents=True, exist_ok=True)
        self.train()
        self.thresholds, self.classificationPerformace = self.tuneModel()
    
    def evaluateModel(self, meanSquaredError, testSplitLabels):
        
        meanSquaredError = meanSquaredError.detach().cpu().numpy()
        
        errorTable = pd.DataFrame({'Reconstruction Error': meanSquaredError, 
                                    'Actual Class': testSplitLabels})
        errorTable = errorTable.sort_values(by = 'Reconstruction Error')
        errorTable['Threshold Bin'] = np.round(errorTable['Reconstruction Error'], 3)
        errorPivot = pd.pivot_table(errorTable, index = 'Threshold Bin', columns = 'Actual Class', aggfunc = 'count').fillna(0)
        errorPivot.columns = [col[1] for col in errorPivot.columns]
        
        errorPivot['Cumulative True Positives'] = sum(errorPivot['surveil']) - errorPivot['surveil'].cumsum()
        errorPivot['Cumulative True Negatives'] = errorPivot['other'].cumsum()
        errorPivot['Cumulative False Negatives'] = errorPivot['surveil'].cumsum()
        errorPivot['Cumulative False Positives'] = sum(errorPivot['other']) - errorPivot['other'].cumsum()
        
        errorPivot['Precision'] = errorPivot['Cumulative True Positives'] / (errorPivot['Cumulative True Positives'] + errorPivot['Cumulative False Positives'])
        errorPivot['Recall'] = errorPivot['Cumulative True Positives'] / (errorPivot['Cumulative True Positives'] + errorPivot['Cumulative False Negatives'])
        errorPivot['Accuracy'] = (errorPivot['Cumulative True Positives'] + errorPivot['Cumulative True Negatives']) / (errorPivot['Cumulative True Positives'] + errorPivot['Cumulative True Negatives'] + errorPivot['Cumulative False Positives'] + errorPivot['Cumulative False Negatives'])
        
        for index, beta in enumerate(self.betas):
            errorPivot[f'F{beta}'] = ((1 + (beta**2)) * errorPivot['Precision'] * errorPivot['Recall']) / ((beta**2 * errorPivot['Precision']) + errorPivot['Recall'])
    
        return errorPivot
    
    def train(self):
        progress_bar = trange(self.epochs, desc = "Epochs")
        for epoch in progress_bar:
            total_loss = 0
            
            # Train Model 
            for batch in self.trainLoader:
                inputs = batch[0]
                
                self.optimizer.zero_grad()
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, inputs)
            
                loss += self.model.l1_activity_regularization(inputs)
            
                loss.backward()
                self.optimizer.step()
        
                total_loss += loss.item()
            avg_loss = total_loss / len(self.trainLoader)
            progress_bar.set_postfix(avg_loss = f"{avg_loss:.4f}")
            self.trainingLosses[epoch] = total_loss
        
            # Evaluate Model
            with torch.no_grad():
                inputs = torch.tensor(self.testSplit, dtype=torch.float32)
                outputs = self.model(inputs)
                mse = torch.mean((inputs - outputs) ** 2, dim=1)

            errorPivot = self.evaluateModel(mse, self.testSplitLabels)

            epochPerformance = torch.tensor(errorPivot[errorPivot.columns[-self.classificationPerformanceByEpoch.shape[0]:]].max(axis = 0).values)
            self.classificationPerformanceByEpoch[:, epoch] = epochPerformance
        
            # Save Model
            new_peaks = torch.nonzero(epochPerformance > self.peakPerformance)
            for peak in new_peaks:
                columntoDrop = [metric for metric in self.performanceMetrics if metric != self.performanceMetrics[peak]]
                self.performanceCurves[self.performanceMetrics[peak]] = errorPivot.drop(columns = columntoDrop)
                modelPath = self.weightsDir / f'best_{self.performanceMetrics[peak]}.pt'
                torch.save(self.model.state_dict(), modelPath)
            self.peak_performance = torch.maximum(self.peakPerformance, epochPerformance)
            torch.save(self.model, self.weightsDir / 'last.pt')
            
    def plotReconsructionError(self):
        
        plt.plot(self.trainingLosses)
        plt.xlabel('Epochs')
        plt.ylabel('Reconstruction Error')
        plt.show();
        
    def plotPerformanceByEpoch(self):
        
        for index in range(self.classificationPerformanceByEpoch.shape[0]):
            plt.plot(self.classificationPerformanceByEpoch[index], label =self.performanceMetrics[index])
        plt.xlabel('Epochs')
        plt.ylabel('Classification Perfomance')
        plt.legend()
        plt.show();
        
    def plotPerformanceByThreshold(self):
        
        for metric, curve in self.performanceCurves.items():
            (line, ) = plt.plot(curve.index, curve[metric], label = metric)
            color = line.get_color()
            plt.plot(curve[metric].idxmax(), curve[metric].max(), marker = "o", 
                     markersize = 7, color = color)
            plt.vlines(x = curve[metric].idxmax(), ymin = 0, 
                       ymax = curve[metric].max(), color = color, linestyle = "--")
        plt.xlabel('Reconstruction Error Threshold')
        plt.ylabel('Classification Perfomance')
        plt.legend()
        plt.show();
            
    def tuneModel(self):
        
        threshold = {metric: curve[metric].idxmax() for metric, curve in self.performanceCurves.items()}
        performance = {metric: curve[metric].max() for metric, curve in self.performanceCurves.items()}
        
        return threshold, performance
            
            