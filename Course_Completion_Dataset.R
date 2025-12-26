install.packages(c("tidyverse", "lubridate", "corrplot", "caret", "gridExtra", "dplyr", "glmnet"))

# Load libraries
library(tidyverse)  # For data manipulation and plotting
library(lubridate)  # For handling dates
library(corrplot)   # For correlation heatmaps
library(caret)   # For machine learning workflows
library(gridExtra)
library(dplyr)
library(glmnet)

# Load raw data 
setwd("C:/code-file/351-proj") 
df = read.csv("Course_Completion_Dataset.csv")

# Initial Inspection
str(df)         # Check data types
summary(df)     # Statistical summary

# Check for duplicate value
cat("Number of missing value:", sum(is.na(df)), "\n")
df <- na.omit(df) # Remove rows with missing values
cat("Number of duplicate rows:", sum(duplicated(df)), "\n")
df <- distinct(df) # Remove duplicate rows

# Remove irrelevant columns
df_temp <- df %>%
  select(-Student_ID, -Name, -Gender, -Course_ID)
head(df_temp,5)

# Correlation Matrix
num_vars <- df_temp %>% select_if(is.numeric) # Select only numeric columns
cor_matrix <- cor(num_vars) # Calculate correlation matrix

# Plot heatmap
corrplot(cor_matrix, method = "color", type = "upper", 
         tl.col = "black", tl.cex = 0.7, addCoef.col = "black", number.cex=0.6)

# Final Feature Selection
df_clean <- df_temp %>%
  select(-Assignments_Missed)
head(df_temp,5)

# Convert categorical text into factors and dates into data objects
cols_to_factor <- c("Education_Level", "Employment_Status", "City", 
                    "Device_Type", "Internet_Connection_Quality", "Course_Name", 
                    "Category", "Course_Level", "Payment_Mode", "Discount_Used", 
                    "Reminder_Emails_Clicked", "Support_Tickets_Raised", 
                    "Satisfaction_Rating", "Completed")

# Check if these columns exist before converting to avoid errors
existing_cols <- intersect(names(df_clean), cols_to_factor)
df_clean[existing_cols] <- lapply(df_clean[existing_cols], as.factor)

# Convert Enrollment_Date to Date type
df_clean$Enrollment_Date <- as.Date(df_clean$Enrollment_Date, format = "%d-%m-%Y")
print(df_clean)

# Univariate Analysis for EDA

# Plotting the Target Variable: Completed
ggplot(df_clean, aes(x = Completed, fill = Completed)) +
  geom_bar() +
  geom_text(stat='count', aes(label=..count..), vjust=-0.5) +
  theme_minimal() +
  labs(title = "Distribution of Course Completion Status", x = "Status", y = "Count")

# Numerical Distribution
p1 <- ggplot(df_clean, aes(x = Quiz_Score_Avg)) +
  geom_histogram(binwidth = 1, fill = "skyblue", color = "black") +
  theme_minimal() +
  labs(title = "Distribution of Quiz Scores")

# Histogram for Time Spent
p2 <- ggplot(df_clean, aes(x = Time_Spent_Hours)) +
  geom_histogram(fill = "lightgreen", color = "black") +
  theme_minimal() +
  labs(title = "Distribution of Time Spent in Hours")

grid.arrange(p1, p2, ncol = 2)

# Bivariate Analysis
ggplot(df_clean, aes(x = Education_Level, fill = Completed)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  theme_minimal() +
  labs(title = "Completion Rate by Education Level", y = "Percentage") +
  coord_flip() # Flips plot for easier reading of labels

# Data splitting
set.seed(123)  

# 70% train, 30% temp (valid + test)
trainIndex <- createDataPartition(df_clean$Completed, p = 0.7, list = FALSE)
train_data <- df_clean[trainIndex, ]
temp_data  <- df_clean[-trainIndex, ]

# Split temp_data into 2/3 validation, 1/3 test (~20% valid, ~10% test overall)
validIndex <- createDataPartition(temp_data$Completed, p = 2/3, list = FALSE)
validation_data <- temp_data[validIndex, ]
test_data <- temp_data[-validIndex, ]

cat("Training set size:", nrow(train_data), "\n")
cat("Validation set size:", nrow(validation_data), "\n")
cat("Test set size:", nrow(test_data), "\n")

# Feature Scaling (Min-Max)

normalize <- function(x, min_val, max_val) {
  (x - min_val) / (max_val - min_val)
}

# Identify numeric columns (excluding target)
num_cols <- train_data %>% select_if(is.numeric) %>% names()

# Calculate min and max from train_data
mins <- sapply(train_data[num_cols], min)
maxs <- sapply(train_data[num_cols], max)

# Normalize train_data
train_data[num_cols] <- mapply(normalize, train_data[num_cols], mins, maxs, SIMPLIFY = FALSE) %>%
  as.data.frame()

# Normalize validation_data using train mins and maxs
validation_data[num_cols] <- mapply(normalize, validation_data[num_cols], mins, maxs, SIMPLIFY = FALSE) %>%
  as.data.frame()

# Normalize test_data using train mins and maxs
test_data[num_cols] <- mapply(normalize, test_data[num_cols], mins, maxs, SIMPLIFY = FALSE) %>%
  as.data.frame()

# ----------------------------------------------
# Classification model building
# ----------------------------------------------

# Select only early-stage features
# Quiz_Score_Avg, Project_Grade, Progress_Percentage, Enrollment_Date, 
# Fee_Paid, Satisfaction_Rating, Completed,
# City, Course name are not included
early_features <- c(
  "Age",
  "Education_Level",
  "Employment_Status",
  "Device_Type",
  "Internet_Connection_Quality",
  "Category",
  "Course_Level",
  "Course_Duration_Days",
  "Instructor_Rating",
  "Login_Frequency",
  "Average_Session_Duration_Min",
  "Video_Completion_Rate",
  "Discussion_Participation",
  "Time_Spent_Hours",
  "Days_Since_Last_Login",
  "Notifications_Checked",
  "Peer_Interaction_Score",
  "Assignments_Submitted",
  "Quiz_Attempts",
  "Rewatch_Count",
  "Payment_Mode",
  "Discount_Used",
  "Payment_Amount",
  "App_Usage_Percentage",
  "Reminder_Emails_Clicked",
  "Support_Tickets_Raised"
) 
train_with_early_features <- train_data[, early_features]
validation_with_early_features <- validation_data[, early_features]
test_with_early_features <- test_data[, early_features]

# Reattach target variable ("Completed")
train_with_early_features$Completed <- train_data$Completed
validation_with_early_features$Completed <- validation_data$Completed
test_with_early_features$Completed <- test_data$Completed

cat("Training set size:", nrow(train_with_early_features), "\n")
# Check whether imbalance class exists or not
prop.table(table(train_with_early_features$Completed))

check_model <- lm(Completed ~ ., data = train_with_early_features)
alias(check_model)

# Logistic Regression on early features
set.seed(123) 
log_model <- train(
  Completed ~ .,
  data = train_with_early_features,
  method = "glmnet",
  family = "binomial",
  trControl = trainControl(method = "cv", number = 5)
)

log_model

# Evaluate on validation set
log_pred <- predict(log_model, validation_with_early_features)

# Confusion matrix
val_confusion_matrix <- table(
  validation_with_early_features$Completed,
  log_pred
)
val_confusion_matrix

# Accuracy
accuracy <- sum(diag(val_confusion_matrix)) / sum(val_confusion_matrix)
print(paste("Validation Accuracy:", accuracy))

# Check feature importance
# Plot top 15 important feature
log_imp <- varImp(log_model)
plot(log_imp, top = 15, main = "Logistic Regression Feature Importance")

# Show important feature in table
imp_df <- data.frame(
  Feature = rownames(log_imp$importance),
  Importance = round(log_imp$importance$Overall, 2)  # Round to 2 decimals
)

imp_df_formatted <- imp_df %>%
  mutate(Importance = round(Importance, 2)) %>%
  arrange(desc(Importance))

# Build early features with strong features only
strong_early_features <- c(
  "Video_Completion_Rate",
  "Assignments_Submitted",
  "Time_Spent_Hours",
  "Days_Since_Last_Login",
  "Payment_Amount",
  "Payment_Mode"
)
train_strong <- train_data[, strong_early_features]
val_strong <- validation_data[, strong_early_features]
test_strong <- test_data[, strong_early_features]

# Reattach target variable ("Completed")
train_strong$Completed <- train_data$Completed
val_strong$Completed <- validation_data$Completed
test_strong$Completed <- test_data$Completed

# Logistic regression on strong early features
set.seed(123)
log_model_strong <- train(
  Completed ~ .,
  data = train_strong,
  method = "glmnet",
  family = "binomial",
  trControl = trainControl(method = "cv", number = 5),
  tuneLength = 10
)

# Evalaute on validation set
val_pred <- predict(log_model_strong, val_strong)

# Confusion matrix
val_strong_confusion_matrix <- table(
  val_strong$Completed,
  val_pred
)
val_strong_confusion_matrix

# Accuracy
accuracy <- sum(diag(val_strong_confusion_matrix)) / sum(val_strong_confusion_matrix)
print(paste("Validation Accuracy:", accuracy))

# Predict on test set
test_pred <- predict(log_model_strong, test_strong)

# Confusion matrix
test_confusion_matrix <- table(
  test_strong$Completed,
  test_pred
)
test_confusion_matrix

# Accuracy
test_accuracy <- sum(diag(test_confusion_matrix)) / sum(test_confusion_matrix)
print(paste("Test Accuracy:", test_accuracy))

# Calculate precision, recall, and F1-score for test
precision <- diag(test_confusion_matrix) / colSums(test_confusion_matrix)
recall <- diag(test_confusion_matrix) / rowSums(test_confusion_matrix)
f1_score <- 2 * (precision * recall) / (precision + recall)

print("Test Precision:")
print(precision)
print("Test Recall:")
print(recall)
print("Test F1-Score:")
print(f1_score)
