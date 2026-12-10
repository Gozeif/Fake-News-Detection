#install.packages(c("rpart", "rpart.plot", "e1071", "randomForest", "tm", "pROC", "corrplot"))
library(tm)            # text cleaning, word counts
library(rpart)         # decision tree (lab 8)
library(rpart.plot)    # drawing the tree (lab 8)
library(e1071)         # Naive Bayes (lab 7) and SVM
library(randomForest)  # Random Forest
library(pROC)          # ROC curve / AUC
library(corrplot)
news <- read.csv("news.csv", stringsAsFactors = FALSE, na.strings = "")
dim(news)                 # rows and columns
names(news)[1:6]          # first 6 column names
str(news[, 1:4])          # type of each column
colSums(is.na(news[, 1:4]))   # how many missing values in each column

table(news$label == "FAKE" | news$label == "REAL")   # how many rows have a correct label

news <- news[, c("title", "text", "label")]
dim(news)

# make the label consistent: remove extra spaces and make it upper case
news$label <- trimws(news$label)    # " FAKE " → "FAKE"
news$label <- toupper(news$label)   # "fake", "Fake" → "FAKE"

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
table(news$label)              # FAKE 3054  REAL 2979

# step 10: final check
colSums(is.na(news))           # 0 0 0
dim(news)                      # 6033 3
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
colnames(words) <- paste0("w_", colnames(words))   # "trump" → "w_trump"
dim(words)                             # 6033 1186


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