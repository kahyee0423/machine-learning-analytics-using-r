install.packages(c("tidyverse", "lubridate", "corrplot", "caret", "gridExtra"))

# Load libraries
library(tidyverse)  # For data manipulation and plotting
library(lubridate)  # For handling dates
library(corrplot)   # For correlation heatmaps
library(caret)   # For machine learning workflows
library(gridExtra)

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
