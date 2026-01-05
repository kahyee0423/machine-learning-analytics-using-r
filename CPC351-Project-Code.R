# ============================================================
# 1. Install & Load Required Packages
# ============================================================

# Install packages (run once)
install.packages(c("tidyverse", "lubridate", "corrplot", 
                   "caret", "gridExtra", "readxl"))

# Load libraries
library(readxl)      # Read Excel files
library(tidyverse)   # Data manipulation & visualization
library(lubridate)   # Date handling
library(corrplot)    # Correlation plots
library(caret)       # Data splitting
library(gridExtra)   # Multiple plots

# ============================================================
# 2. Set Working Directory & Load Dataset
# ============================================================

setwd("C:/Users/USER/Documents/CPC351-Project")

# Load Excel dataset
df <- read_excel("Customer_Purchase_Behavior_datasets.xlsx")

# Initial inspection
str(df)       # Check structure & data types
summary(df)   # Summary statistics

# ============================================================
# 3. Handle Missing Values & Duplicates
# ============================================================

# Count missing values
cat("Number of missing values:", sum(is.na(df)), "\n")

# Remove rows with missing values
df <- na.omit(df)

# Count duplicate rows
cat("Number of duplicate rows:", sum(duplicated(df)), "\n")

# Remove duplicate records
df <- distinct(df)

# ============================================================
# 4. Remove Irrelevant Identifier Columns
# ============================================================

# Remove ID columns that do not contribute to analysis
df_clean <- df %>%
  select(-Customer_ID, -Transaction_ID, -Product_ID)

# Preview cleaned data
head(df_clean, 5)

# ============================================================
# 5. Correlation Matrix (Numeric Variables)
# ============================================================

# Select numeric variables only
num_vars <- df_clean %>% select_if(is.numeric)

# Compute correlation matrix
cor_matrix <- cor(num_vars)

# Plot correlation heatmap
corrplot(cor_matrix,
         method = "color",
         type = "upper",
         tl.col = "black",
         tl.cex = 0.7,
         addCoef.col = "black",
         number.cex = 0.6)

# ============================================================
# 6. Convert Categorical Variables to Factors
# ============================================================

cols_to_factor <- c("Gender", "City", "Customer_Segment",
                    "Product_Category", "Payment_Method",
                    "Discount_Applied", "Preferred_Shopping_Time",
                    "Customer_Satisfaction_Rating")

# Convert only existing columns to avoid errors
existing_cols <- intersect(names(df_clean), cols_to_factor)
df_clean[existing_cols] <- lapply(df_clean[existing_cols], as.factor)

str(df_clean)

# ============================================================
# 7. Univariate Analysis (EDA)
# ============================================================

# Distribution of Customer Satisfaction Rating
ggplot(df_clean, aes(x = Customer_Satisfaction_Rating,
                     fill = Customer_Satisfaction_Rating)) +
  geom_bar() +
  geom_text(stat = "count", aes(label = ..count..), vjust = -0.5) +
  theme_minimal() +
  labs(title = "Distribution of Customer Satisfaction Rating",
       x = "Customer Satisfaction Rating",
       y = "Count")


# ============================================================
# 8. Numerical Distributions
# ============================================================

# Histogram for Total Spending
p1 <- ggplot(df_clean, aes(x = Total_Spent)) +
  geom_histogram(fill = "skyblue", color = "black") +
  theme_minimal() +
  labs(title = "Distribution of Total Spending")

# Histogram for Quantity Purchased
p2 <- ggplot(df_clean, aes(x = Quantity)) +
  geom_histogram(fill = "lightgreen", color = "black") +
  theme_minimal() +
  labs(title = "Distribution of Purchase Quantity")

# Display plots side by side
grid.arrange(p1, p2, ncol = 2)

# ============================================================
# 9. Feature Engineering: Promotion Targeting
# ============================================================

# Check if the required column exists to avoid runtime errors
if ("Last_Purchase_Days_Ago" %in% colnames(df_clean)) {
  
  # Create Send_Promotions column based on last purchase activity
  df_clean <- df_clean %>%
    mutate(Send_Promotions = ifelse(Last_Purchase_Days_Ago > 180, "Yes", "No"))

  # prevents data leakage prob
  df_clean <- df_clean %>% select(-Last_Purchase_Days_Ago)
  
} else {
  stop("Column 'Last_Purchase_Days_Ago' not found in the dataset.")
}

# Convert to factor for classification tasks (optional but recommended)
df_clean$Send_Promotions <- as.factor(df_clean$Send_Promotions)

# Verify the new column
table(df_clean$Send_Promotions)

# Preview relevant columns
head(df_clean[, c("Last_Purchase_Days_Ago", "Send_Promotions")])

# ============================================================
# 10. Data Splitting (70% Train, 20% Validation, 10% Test)
# ============================================================

set.seed(123)

# Training set (70%)
trainIndex <- createDataPartition(df_clean$Send_Promotions,
                                  p = 0.7, list = FALSE)

train_data <- df_clean[trainIndex, ]
temp_data  <- df_clean[-trainIndex, ]

# Validation (20%) and Test (10%)
validIndex <- createDataPartition(temp_data$Send_Promotions,
                                  p = 2/3, list = FALSE)

validation_data <- temp_data[validIndex, ]
test_data <- temp_data[-validIndex, ]

# Display dataset sizes
cat("Training set size:", nrow(train_data), "\n")
cat("Validation set size:", nrow(validation_data), "\n")
cat("Test set size:", nrow(test_data), "\n")

# ============================================================
# 11. Feature Scaling (Min–Max Normalization)
# ============================================================

# Min–Max normalization function
normalize <- function(x, min_val, max_val) {
  (x - min_val) / (max_val - min_val)
}

# Identify numeric columns (exclude target variable)
num_cols <- train_data %>% select_if(is.numeric) %>% names()

# Compute min & max from training data
mins <- sapply(train_data[num_cols], min)
maxs <- sapply(train_data[num_cols], max)

# Normalize datasets using training statistics
train_data[num_cols] <- mapply(normalize, train_data[num_cols],
                               mins, maxs, SIMPLIFY = FALSE) %>% as.data.frame()

validation_data[num_cols] <- mapply(normalize, validation_data[num_cols],
                                    mins, maxs, SIMPLIFY = FALSE) %>% as.data.frame()

test_data[num_cols] <- mapply(normalize, test_data[num_cols],
                              mins, maxs, SIMPLIFY = FALSE) %>% as.data.frame()

# ============================================================
# 12. Built Model
# ============================================================

# Set up cross-validation
cross_validation <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary
)

set.seed(123)

# Train the SVM model
svm_model <- train(
  Send_Promotions ~ Age +
    Gender +
    Income +
    Location +
    Total_Spent +
    Customer_Satisfaction_Rating,
  data = train_data,
  method = "svmRadial",
  trControl = cross_validation,
  metric = "ROC",
  preProcess = c("center", "scale")
)

# Validation predictions
validation_pred <- predict(svm_model, validation_data)

# Confusion matrix for validation data
validation_confusion_matrix <- table(Actual = validation_data$Send_Promotions, Predicted = validation_pred)
print(validation_confusion_matrix)

# Calculate test accuracy
accuracy <- sum(diag(validation_confusion_matrix)) / sum(validation_confusion_matrix)
cat("Accuracy: ", round(accuracy, 4), "\n")

# Test predictions
test_pred <- predict(svm_model, test_data)

# Confusion matrix for test data
test_confusion_matrix <- table(Actual = test_data$Send_Promotions, Predicted = test_pred)
print(test_confusion_matrix)

# Convert table to matrix for calculation
cm <- as.matrix(test_confusion_matrix)

# Calculate test accuracy, precision, recall, and F1-score
accuracy  <- sum(diag(cm)) / sum(cm)
precision <- cm["Yes","Yes"] / sum(cm[,"Yes"])
recall <- cm["Yes","Yes"] / sum(cm["Yes",])
f1_score  <- 2 * precision * recall / (precision + recall)

cat("Accuracy: ", round(accuracy, 4), "\n")
cat("Precision:", round(precision, 4), "\n")
cat("Recall:   ", round(recall, 4), "\n")
cat("F1-score: ", round(f1_score, 4), "\n")
