library(tm)            # text cleaning, word counts
library(rpart)         # decision tree (lab 8)
library(rpart.plot)    # drawing the tree (lab 8)
library(e1071)         # Naive Bayes (lab 7) and SVM
library(randomForest)  # Random Forest
library(pROC)          # ROC curve / AUC

news <- read.csv("news.csv", stringsAsFactors = FALSE, na.strings = "")
dim(news)
names(news)[1:6]
str(news[, 1:4])
table(news$label)
