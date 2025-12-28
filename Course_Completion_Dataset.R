install.packages(c("corrplot", "dplyr", "cluster", "ggplot2", "gridExtra"))

# Load libraries
library(dplyr)
library(cluster)
library(corrplot)   # For correlation heatmaps
library(ggplot2)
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

#Exploratory data analysis (eda)

# Target Variable Plot
p_target <- ggplot(df, aes(x = Completed, fill = Completed)) +
  geom_bar() +
  geom_text(stat='count', aes(label=..count..), vjust=-0.5) +
  theme_minimal() +
  labs(title = "Distribution of Completion Status")

# Bivariate Analysis (Education vs Completed)
p_bi <- ggplot(df, aes(x = Education_Level, fill = Completed)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  theme_minimal() +
  labs(title = "Completion by Education", y = "Percentage") +
  coord_flip()

# Show EDA plots
print(p_target)
print(p_bi)

# Select the numeric columns for the Input
clustering_features <- c("Login_Frequency", 
                         "Average_Session_Duration_Min", 
                         "Video_Completion_Rate",
                         "Time_Spent_Hours", 
                         "Peer_Interaction_Score",
                         "Discussion_Participation",
                         "Assignments_Submitted",
                         "Rewatch_Count")

df_clustering <- df %>% select(all_of(clustering_features))

# Correlation Matrix
cor_matrix <- cor(df_clustering)

# Plot heatmap to check for multicolinearity problem
corrplot(cor_matrix, method = "color", type = "upper", 
         tl.col = "black", tl.cex = 0.7, addCoef.col = "black", number.cex=0.6)

# Feature Scaling (Z-Score Standardization)
df_scaled <- scale(df_clustering)

# The Clustering Algorithm (K-Means) 
set.seed(123)

# K=5 (as per persona hypothesis)
kmeans_result <- kmeans(df_scaled, centers = 5, nstart = 25)

# Attach Results back to the Main Data
df$Cluster_Label <- as.factor(kmeans_result$cluster)

# Visualize the Profiles
cluster_summary <- df %>%
  group_by(Cluster_Label) %>%
  summarise(
    Avg_Time_Spent = mean(Time_Spent_Hours),
    Avg_Login_Freq = mean(Login_Frequency),
    Avg_Video_Comp = mean(Video_Completion_Rate),
    Avg_Peer_Score = mean(Peer_Interaction_Score),
    Avg_Assignments = mean(Assignments_Submitted),
    Count = n()
  )

print(cluster_summary)

ggplot(df, aes(x = Cluster_Label, fill = Completed)) +
  geom_bar(position = "fill") +
  labs(title = "Completion Rate by Cluster Profile", 
       subtitle = "Do certain personas fail more often?",
       y = "Proportion",
       x = "Student Persona (Cluster)")
