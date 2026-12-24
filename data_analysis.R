#install.packages(c("rpart", "rpart.plot", "e1071", "randomForest", "tm", "corrplot","caret","wordcloud"))

library(tm)            # text cleaning, word counts
library(rpart)         # decision tree
library(rpart.plot)    # drawing the tree
library(e1071)         # Naive Bayes and SVM
library(randomForest)
library(corrplot)
library(caret)
library(wordcloud)

news <- read.csv("news.csv", stringsAsFactors = FALSE, na.strings = "")
dim(news)
names(news)[1:6]
str(news[, 1:4])
colSums(is.na(news[, 1:4]))


news <- news[, c("title", "text", "label")]
dim(news)

news$label <- trimws(news$label)
news$label <- toupper(news$label)

table(news$label == "FAKE" | news$label == "REAL")

news <- news[news$label %in% c("FAKE", "REAL"), ]
dim(news)
table(news$label)

colSums(is.na(news))

news$title <- trimws(news$title)
news$text  <- trimws(news$text)

sum(news$text == "" | news$title == "")
news <- news[news$text != "" & news$title != "", ]
dim(news)

sum(duplicated(news$text))
news <- news[!duplicated(news$text), ]
dim(news)


news$label <- as.factor(news$label)
str(news)
table(news$label)

colSums(is.na(news))
dim(news)
prop.table(table(news$label))

# ---------------- FEATURE ENGINEERING ----------------

news$title_words <- lengths(strsplit(news$title, "\\s+"))   # words in title
news$text_words  <- lengths(strsplit(news$text, "\\s+"))    # words in text
news$title_caps  <- nchar(gsub("[^A-Z]", "", news$title))   # capital letters in title
news$exclamation <- nchar(gsub("[^!]", "", news$text))      # "!" in text
news$question    <- nchar(gsub("[^?]", "", news$text))      # "?" in text

head(news[, c("label", "title_words", "text_words", "title_caps", "exclamation", "question")])
summary(news[, c("title_words", "text_words", "title_caps", "exclamation", "question")])

# ---- outliers ----
boxplot(news$text_words, main = "Words in text", horizontal = TRUE)
boxplot(title_caps ~ label, data = news, main = "Capital letters in title", col = c("red", "blue"))

Q1 <- quantile(news$title_caps, 0.25)
Q3 <- quantile(news$title_caps, 0.75)
upper <- Q3 + 1.5 * (Q3 - Q1)
outliers <- news$title_caps > upper
sum(outliers)
table(news$label[outliers])

corpus <- VCorpus(VectorSource(news$text))

corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, content_transformer(function(x) gsub("[^a-z ]", " ", x)))
corpus <- tm_map(corpus, removeWords, stopwords("english"))
corpus <- tm_map(corpus, stripWhitespace)

dtm <- DocumentTermMatrix(corpus)
dtm

dtm <- removeSparseTerms(dtm, 0.95)
dtm

freq <- sort(colSums(as.matrix(dtm)), decreasing = TRUE)
head(freq, 10)

words <- as.data.frame(as.matrix(dtm))
colnames(words) <- paste0("w_", colnames(words))
dim(words)


# ---- correlation ----
news$is_fake <- ifelse(news$label == "FAKE", 1, 0)

nums <- news[, c("title_words", "text_words", "title_caps", "exclamation", "question", "is_fake")]
cor_matrix <- cor(nums)
round(cor_matrix, 2)

corrplot(cor_matrix, method = "color", addCoef.col = "black", type = "upper",
         tl.col = "black", main = "Correlation map", mar = c(0, 0, 2, 0))

cor.test(news$title_caps, news$is_fake)

word_cor <- cor(words, news$is_fake)[, 1]
word_cor <- sort(word_cor)

head(word_cor, 10)
tail(word_cor, 10)

top <- c(head(word_cor, 10), tail(word_cor, 10))
par(mar = c(5, 9, 3, 1))
barplot(top, horiz = TRUE, las = 1, col = ifelse(top > 0, "red", "green"),
        main = "Words linked to FAKE (red) and REAL (green)", xlab = "correlation")
par(mar = c(5, 4, 4, 2))


# ---------------- FINAL DATA + SPLIT ----------------
data <- cbind(news[, c("label", "title_words", "text_words", "title_caps",
                       "exclamation", "question")], words)
dim(data)

set.seed(123)
idx   <- sample(1:nrow(data), 0.8 * nrow(data))
train <- data[idx, ]
test  <- data[-idx, ]

dim(train); dim(test)
prop.table(table(train$label))
prop.table(table(test$label))

evaluate <- function(pred, actual, name) {
  cm <- confusionMatrix(pred, actual, positive = "FAKE", mode = "everything")
  print(cm)
  data.frame(Model     = name,
             Accuracy  = round(cm$overall["Accuracy"], 3),
             Precision = round(cm$byClass["Precision"], 3),
             Recall    = round(cm$byClass["Recall"], 3),
             F1        = round(cm$byClass["F1"], 3),
             row.names = NULL)
}

# ---- MODEL 1: Naive Bayes ----
nb_model <- naiveBayes(label ~ ., data = train)
nb_pred  <- predict(nb_model, test)
nb_res   <- evaluate(nb_pred, test$label, "Naive Bayes")

# ---- MODEL 2: Decision Tree ----
dt_model <- rpart(label ~ ., data = train, method = "class")
dt_pred  <- predict(dt_model, test, type = "class")
dt_res   <- evaluate(dt_pred, test$label, "Decision Tree")
rpart.plot(dt_model)

# ---- MODEL 3: Random Forest ----
set.seed(123)
rf_model <- randomForest(label ~ ., data = train, ntree = 100)
rf_pred  <- predict(rf_model, test)
rf_res   <- evaluate(rf_pred, test$label, "Random Forest")

# ---- MODEL 4: SVM ----
svm_model <- svm(label ~ ., data = train, kernel = "linear")
svm_pred  <- predict(svm_model, test)
svm_res   <- evaluate(svm_pred, test$label, "SVM")

# TF-IDF: rare, distinctive words count more; long articles don't dominate
w   <- log1p(as.matrix(words))                         # damp repeated words
idf <- log(length(idx) / colSums(w[idx, ] > 0))        # rarer word = bigger weight
w   <- sweep(w, 2, idf, "*")
w   <- 10 * w / pmax(sqrt(rowSums(w^2)), 1e-9)         # same total size for every article

# style features on one scale, using the training articles only
s <- as.matrix(news[, c("title_words", "text_words", "title_caps", "exclamation", "question")])
s <- scale(s, colMeans(s[idx, ]), apply(s[idx, ], 2, sd))

x <- cbind(w, s)
svm_tfidf <- svm(x[idx, ], news$label[idx], kernel = "linear", cost = 0.005, scale = FALSE)
mean(predict(svm_tfidf, x[-idx, ]) == news$label[-idx])   # 0.911

svm2_pred <- predict(svm_tfidf, x[-idx, ])
svm2_res  <- evaluate(svm2_pred, test$label, "SVM (TF-IDF)")

# ---- compare all models ----
results <- rbind(nb_res, dt_res, rf_res, svm_res, svm2_res)
results

# bar chart of accuracy for each model
par(mar = c(5, 4, 4, 2))
bp <- barplot(results$Accuracy, names.arg = results$Model,
              col = c("orange", "skyblue", "darkgreen", "purple", "pink"),
              ylim = c(0, 1), main = "Model Accuracy Comparison", ylab = "Accuracy")
text(bp, results$Accuracy + 0.04, labels = results$Accuracy)   # write the value above each bar


# ---------------- FEATURE IMPACT ----------------
num_cols  <- c("title_words", "text_words", "title_caps", "exclamation", "question")
word_cols <- colnames(words)

set.seed(123)
# 1) number features only
rf_num  <- randomForest(x = train[, num_cols], y = train$label, ntree = 100)
num_res <- evaluate(predict(rf_num, test[, num_cols]), test$label, "Numbers only")

# 2) word features only
rf_word  <- randomForest(x = train[, word_cols], y = train$label, ntree = 100)
word_res <- evaluate(predict(rf_word, test[, word_cols]), test$label, "Words only")

# 3) both (we already have it)
both_res <- rf_res
both_res$Model <- "Numbers + Words"

impact <- rbind(num_res, word_res, both_res)
impact

bp <- barplot(impact$Accuracy, names.arg = impact$Model,
              col = c("tomato", "steelblue", "darkgreen"), ylim = c(0, 1),
              main = "Impact of Features (Random Forest)", ylab = "Accuracy")
text(bp, impact$Accuracy + 0.04, labels = impact$Accuracy)

# ---------------- EXTRA PLOTS ----------------
# 1) most important features in Random Forest
varImpPlot(rf_model, n.var = 15, main = "Top 15 Important Features")

# 2) word clouds: FAKE vs REAL

fake_freq <- sort(colSums(words[news$label == "FAKE", ]), decreasing = TRUE)
real_freq <- sort(colSums(words[news$label == "REAL", ]), decreasing = TRUE)
names(fake_freq) <- sub("w_", "", names(fake_freq))   # remove the "w_"
names(real_freq) <- sub("w_", "", names(real_freq))

par(mfrow = c(1, 2), mar = c(0, 0, 2, 0))              # two plots side by side
set.seed(123)
wordcloud(names(fake_freq), fake_freq, max.words = 25, scale = c(2.5, 0.6),
          random.order = FALSE, colors = "red")
title("FAKE")
wordcloud(names(real_freq), real_freq, max.words = 25, scale = c(2.5, 0.6),
          random.order = FALSE, colors = "darkgreen")
title("REAL")
par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))

# visualize relations
barplot(table(news$label), col = c("red", "darkgreen"), main = "FAKE vs REAL")
hist(news$text_words, breaks = 50, col = "skyblue", main = "Words per article",xlab="text words")
boxplot(text_words ~ label, data = news, col = c("red", "darkgreen"),
        main = "Article length by label", outline = FALSE)
