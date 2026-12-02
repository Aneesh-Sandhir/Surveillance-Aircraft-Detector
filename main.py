#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 21:20:07 2026

@author: asandhir
"""

from Extract import Extract
from Transform import Transform
from Load import Load, Autoencoder

import torch
import matplotlib.pyplot as plt
from pathlib import Path

data_directory = Path("/Users/asandhir/Documents/Autoencoder Tutorials/data")
featuresPath = data_directory / "planes_features.csv"
labelsPath = data_directory / "train.csv"

extractObj = Extract(featuresPath, labelsPath)

transformObj = Transform(extractObj.unlabeledData, extractObj.labeledData)

loadObj = Load(transformObj.trainSet, transformObj.valSet,
               transformObj.valSetLabels)
loadObj.plotReconsructionError()
loadObj.plotPerformanceByEpoch()
loadObj.plotPerformanceByThreshold()

testData = transformObj.testSet
testData = torch.tensor(testData, dtype=torch.float32)

model = Autoencoder(testData.shape[1])
model_state = torch.load('weights/best_F1.pt', map_location="cpu", weights_only=False)
model.load_state_dict(model_state)
model.eval()

with torch.no_grad():
    predictions = model(testData)
    reconstruction_error = torch.mean((testData - predictions) ** 2, dim=1)
   
cmap = plt.get_cmap("tab10")    
plt.scatter(range(len(reconstruction_error)), reconstruction_error, 
            s = 2, color = 'gray')
for index, (metric, threshold) in enumerate(loadObj.thresholds.items()):
    plt.hlines(threshold, xmin = 0, xmax = len(reconstruction_error), 
               color = cmap(index), label = f"Peak {metric}")
plt.ylabel('Reconstruction Error')
plt.legend()
plt.xticks([]);    