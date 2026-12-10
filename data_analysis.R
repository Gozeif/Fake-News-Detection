#install.packages(c("rpart", "rpart.plot", "e1071", "randomForest", "tm", "corrplot","caret","wordcloud"))

library(tm)            # text cleaning, word counts
library(rpart)         # decision tree (lab 8)
library(rpart.plot)    # drawing the tree (lab 8)
library(e1071)         # Naive Bayes (lab 7) and SVM
library(randomForest)  # Random Forest
library(corrplot)
library(caret)
library(wordcloud)

news <- read.csv("news.csv", stringsAsFactors = FALSE, na.strings = "")
dim(news)                 # rows and columns
names(news)[1:6]          # first 6 column names
str(news[, 1:4])          # type of each column
colSums(is.na(news[, 1:4]))   # how many missing values in each column


news <- news[, c("title", "text", "label")]
dim(news)

# make the label consistent: remove extra spaces and make it upper case
news$label <- trimws(news$label)    # " FAKE " → "FAKE"
news$label <- toupper(news$label)   # "fake", "Fake" → "FAKE"

table(news$label == "FAKE" | news$label == "REAL")   # how many rows have a correct label

# remove broken rows (their label is not FAKE or REAL)
news <- news[news$label %in% c("FAKE", "REAL"), ]
dim(news)
table(news$label)

# check missing values after removing broken rows
colSums(is.na(news))

# step 5: remove spaces at the start and end of title and text
news$title <- trimws(news$title)
news$text  <- trimws(news$text)

# step 6: remove articles with empty title or text (they were only spaces)
sum(news$text == "" | news$title == "")
news <- news[news$text != "" & news$title != "", ]
dim(news)

# step 7: remove duplicated articles
sum(duplicated(news$text))
news <- news[!duplicated(news$text), ]
dim(news)


# step 9: make the label a factor (needed for classification models)
news$label <- as.factor(news$label)
str(news)
table(news$label)              # FAKE 3059  REAL 2979

# step 10: final check
colSums(is.na(news))           # 0 0 0
dim(news)                      # 6038 3
prop.table(table(news$label))  # FAKE 0.506  REAL 0.494  → balanced

# ---------------- PART 2: FEATURE ENGINEERING ----------------

# number features
news$title_words <- lengths(strsplit(news$title, "\\s+"))   # words in title
news$text_words  <- lengths(strsplit(news$text, "\\s+"))    # words in text
news$title_caps  <- nchar(gsub("[^A-Z]", "", news$title))   # capital letters in title
news$exclamation <- nchar(gsub("[^!]", "", news$text))      # "!" in text
news$question    <- nchar(gsub("[^?]", "", news$text))      # "?" in text

head(news[, c("label", "title_words", "text_words", "title_caps", "exclamation", "question")])
summary(news[, c("title_words", "text_words", "title_caps", "exclamation", "question")])

# ---- outliers ----
# boxplots to see the outliers
boxplot(news$text_words, main = "Words in text", horizontal = TRUE)
boxplot(title_caps ~ label, data = news, main = "Capital letters in title", col = c("red", "blue"))

# count outliers with the IQR rule
Q1 <- quantile(news$title_caps, 0.25)
Q3 <- quantile(news$title_caps, 0.75)
upper <- Q3 + 1.5 * (Q3 - Q1)
outliers <- news$title_caps > upper
sum(outliers)                       # 228
table(news$label[outliers])         # almost all FAKE → outliers are useful, keep them
# word features: count how many times each common word appears in each article

# 1) put all articles in a corpus
corpus <- VCorpus(VectorSource(news$text))

# 2) clean the text
corpus <- tm_map(corpus, content_transformer(tolower))      # "Trump" → "trump"
corpus <- tm_map(corpus, content_transformer(function(x) gsub("[^a-z ]", " ", x)))  # keep letters only
corpus <- tm_map(corpus, removeWords, stopwords("english")) # remove "the", "is", "and" ...
corpus <- tm_map(corpus, stripWhitespace)                   # remove extra spaces

# 3) make the word count table (one row per article, one column per word)
dtm <- DocumentTermMatrix(corpus)
dtm                                    # ~62,000 different words

# 4) keep only words that appear in at least 5% of articles
dtm <- removeSparseTerms(dtm, 0.95)
dtm                                    # ~1,186 words

# 5) most common words
freq <- sort(colSums(as.matrix(dtm)), decreasing = TRUE)
head(freq, 10)

# 6) turn it into a data frame and give the columns safe names
words <- as.data.frame(as.matrix(dtm))
colnames(words) <- paste0("w_", colnames(words))   # "trump" → "w_trump"     // 3shan fih klmat mhgoza fi el R
dim(words)                             # 6038 1186


# ---- correlation ----
# make the label a number so we can correlate it (FAKE = 1, REAL = 0)
news$is_fake <- ifelse(news$label == "FAKE", 1, 0)

nums <- news[, c("title_words", "text_words", "title_caps", "exclamation", "question", "is_fake")]
cor_matrix <- cor(nums)
round(cor_matrix, 2)

# correlation map
corrplot(cor_matrix, method = "color", addCoef.col = "black", type = "upper",
         tl.col = "black", main = "Correlation map", mar = c(0, 0, 2, 0))

# is the strongest one significant?  H0: correlation = 0
cor.test(news$title_caps, news$is_fake)

# correlation of each word with FAKE (positive = fake word, negative = real word)
word_cor <- cor(words, news$is_fake)[, 1]
word_cor <- sort(word_cor)

head(word_cor, 10)    # words linked to REAL news
tail(word_cor, 10)    # words linked to FAKE news

# barplot of the top 10 on each side
top <- c(head(word_cor, 10), tail(word_cor, 10))
par(mar = c(5, 9, 3, 1))
barplot(top, horiz = TRUE, las = 1, col = ifelse(top > 0, "red", "green"),
        main = "Words linked to FAKE (red) and REAL (green)", xlab = "correlation")
par(mar = c(5, 4, 4, 2))


# ---------------- PART 3: FINAL DATA + SPLIT ----------------
# combine label + number features + word features
data <- cbind(news[, c("label", "title_words", "text_words", "title_caps",
                       "exclamation", "question")], words)
dim(data)                     # 6038 rows, 1192 columns

# 80% train, 20% test
set.seed(123)                 # so the split is the same every time
idx   <- sample(1:nrow(data), 0.8 * nrow(data))
train <- data[idx, ]
test  <- data[-idx, ]

dim(train); dim(test)
prop.table(table(train$label))   # still balanced?
prop.table(table(test$label))

# evaluate any model with the ready confusionMatrix
evaluate <- function(pred, actual, name) {
  cm <- confusionMatrix(pred, actual, positive = "FAKE", mode = "everything")
  print(cm)                                   # full output for the report
  data.frame(Model     = name,
             Accuracy  = round(cm$overall["Accuracy"], 3),
             Precision = round(cm$byClass["Precision"], 3),
             Recall    = round(cm$byClass["Recall"], 3),
             F1        = round(cm$byClass["F1"], 3),
             row.names = NULL)
}

# ---- MODEL 1: Naive Bayes (lab 7) ----
nb_model <- naiveBayes(label ~ ., data = train)
nb_pred  <- predict(nb_model, test)
nb_res   <- evaluate(nb_pred, test$label, "Naive Bayes")

# ---- MODEL 2: Decision Tree (lab 8) ----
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

# ---- compare all models ----
results <- rbind(nb_res, dt_res, rf_res, svm_res)
results

# bar chart of accuracy for each model
par(mar = c(5, 4, 4, 2))
bp <- barplot(results$Accuracy, names.arg = results$Model,
              col = c("orange", "skyblue", "darkgreen", "purple"),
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

par(mfrow = c(1, 2))                                   # two plots side by side
wordcloud(names(fake_freq), fake_freq, max.words = 80, colors = "red")
title("FAKE")
wordcloud(names(real_freq), real_freq, max.words = 80, colors = "darkgreen")
title("REAL")
par(mfrow = c(1, 1))

# visualize relations
barplot(table(news$label), col = c("red", "darkgreen"), main = "FAKE vs REAL")
hist(news$text_words, breaks = 50, col = "skyblue", main = "Words per article",xlab="text words")
boxplot(text_words ~ label, data = news, col = c("red", "darkgreen"),
        main = "Article length by label", outline = FALSE)