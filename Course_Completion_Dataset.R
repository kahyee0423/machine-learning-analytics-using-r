install.packages("tidyverse")
install.packages("caret")
install.packages("corrplot")
install.packages("gridExtra")
install.packages("cluster")
install.packages("rpart")
install.packages("rpart.plot")

# Load libraries
library(tidyverse) 
library(caret)      
library(corrplot)   
library(gridExtra) 
library(cluster)   
library(rpart)     
library(rpart.plot) 

# Load Data
setwd("C:/code-file/351-proj") 
df = read.csv("Course_Completion_Dataset.csv")

# Remove missing values
cat("Original Rows:", nrow(df), "\n")
df <- na.omit(df)

# Remove duplicates
df <- distinct(df)
cat("Cleaned Rows:", nrow(df), "\n")

# Remove irrelevant columns for analysis (IDs, Names)
df_clean <- df %>%
  select(-Student_ID, -Name, -Gender, -Course_ID, 
         -Progress_Percentage, 
         -Project_Grade,       
         -Enrollment_Date)     

# Convert Target Variable to Factor (Critical for Classification later)
df_clean$Completed <- as.factor(df_clean$Completed)

# Target Variable Plot
p1 <- ggplot(df_clean, aes(x = Completed, fill = Completed)) +
  geom_bar() +
  geom_text(stat='count', aes(label=..count..), vjust=-0.5) +
  theme_minimal() +
  labs(title = "Target: Completion Status")

# Time Spent Distribution
p2 <- ggplot(df_clean, aes(x = Time_Spent_Hours)) +
  geom_histogram(fill = "lightgreen", color = "black", bins=30) +
  theme_minimal() +
  labs(title = "Dist. of Time Spent")

grid.arrange(p1, p2, ncol = 2)

# Correlation Matrix (Numeric only)
num_vars <- df_clean %>% select_if(is.numeric)
cor_matrix <- cor(num_vars)
corrplot(cor_matrix, method = "color", type = "upper", 
         tl.col = "black", tl.cex = 0.6, number.cex=0.5)

# Select specific behavioral features for clustering
clustering_features <- c("Login_Frequency", 
                         "Average_Session_Duration_Min", 
                         "Video_Completion_Rate",
                         "Time_Spent_Hours", 
                         "Peer_Interaction_Score",
                         "Discussion_Participation",
                         "Assignments_Submitted",
                         "Rewatch_Count")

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

#define the scaling logic using ONLY training data
preproc_model <- preProcess(train_data[, clustering_features], method = c("center", "scale"))

train_scaled <- predict(preproc_model, train_data[, clustering_features])
valid_scaled <- predict(preproc_model, validation_data[, clustering_features])
test_scaled  <- predict(preproc_model, test_data[, clustering_features])

set.seed(123)
kmeans_result <- kmeans(train_scaled, centers = 5, nstart = 25)

train_data$Cluster_Label <- as.factor(kmeans_result$cluster)

find_closest_cluster <- function(data, centers) {
  apply(data, 1, function(row) {
    which.min(colSums((t(centers) - row)^2))
  })
}

# Assign labels to Validation and Test based on Training Centroids
validation_data$Cluster_Label <- factor(find_closest_cluster(valid_scaled, kmeans_result$centers),
                                        levels = levels(train_data$Cluster_Label))
test_data$Cluster_Label <- factor(find_closest_cluster(test_scaled, kmeans_result$centers),
                                  levels = levels(train_data$Cluster_Label))

# Summary Table
cluster_summary <- train_data %>%
  group_by(Cluster_Label) %>%
  summarise(
    Avg_Time_Spent_Hours = round(mean(Time_Spent_Hours), 2),
    Avg_Login_Frequency = round(mean(Login_Frequency), 2),
    Avg_Video_Completion = round(mean(Video_Completion_Rate), 2),
    Avg_Assignment = round(mean(Assignments_Submitted), 2),
    Count = n()
  )
print(cluster_summary)

# Visualizing Completion by Cluster
ggplot(train_data, aes(x = Cluster_Label, fill = Completed)) +
  geom_bar(position = "fill") +
  labs(title = "Completion Rate by Cluster Persona", 
       y = "Proportion", x = "Cluster") +
  scale_y_continuous(labels = scales::percent)

cat("\nStart Training Decision Tree Model\n")

# Train initial tree on TRAIN data
tree_model <- rpart(Completed ~ ., 
                    data = train_data, 
                    method = "class", 
                    control = rpart.control(cp = 0.001)) #make it default by 0.001

# Print the table to see the error rates
printcp(tree_model)

cp_table <- printcp(tree_model)

# Find minimum xerror and its std dev
min_xerror <- min(cp_table[, "xerror"])
min_xerror_std <- cp_table[which.min(cp_table[, "xerror"]), "xstd"]
threshold <- min_xerror + min_xerror_std

# Find smallest cp with xerror <= 1-SE threshold (1-SE rule)
good_cp_rows <- which(cp_table[, "xerror"] <= threshold)
best_cp_1se <- cp_table[min(good_cp_rows), "CP"]
cat("Chosen cp by 1-SE rule:", best_cp_1se, "\n")

# Prune tree with cp chosen by 1-SE rule
tree_model_final <- prune(tree_model, cp = best_cp_1se)

rpart.plot(tree_model_final, 
           type = 5, 
           extra = 104, 
           tweak = 1.0, 
           box.palette = "RdBu",
           shadow.col = "gray",
           main = "Decision Tree: Top Predictors of Completion")

# Predict on test data using pruned model
cat("\nEvaluating on test data\n")
predictions <- predict(tree_model_final, test_data, type = "class")

# Confusion matrix and stats
conf_matrix <- confusionMatrix(predictions, test_data$Completed)
print(conf_matrix)

# Calculate detailed metrics
accuracy <- conf_matrix$overall['Accuracy']
precision <- conf_matrix$byClass['Pos Pred Value']   
recall <- conf_matrix$byClass['Sensitivity']         
f1 <- 2 * ((precision * recall) / (precision + recall))

cat(sprintf("\nAccuracy: %.4f\nPrecision: %.4f\nRecall: %.4f\nF1 Score: %.4f\n", 
            accuracy, precision, recall, f1))

# Variable Importance
cat("\nVariable Importance:\n")
print(tree_model_final$variable.importance)

importance_df <- data.frame(
  Feature = names(tree_model_final$variable.importance),
  Importance = as.numeric(tree_model_final$variable.importance)
)

ggplot(importance_df, aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "steelblue", color = "black", alpha = 0.8) +
  coord_flip() +  # Flip coordinates for easier reading
  theme_minimal() +
  labs(
    title = "Decision Tree Variable Importance",
    subtitle = "Relative contribution of features to the prediction model",
    x = "Feature",
    y = "Importance Score"
  ) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    axis.text.y = element_text(size = 10)
  )
