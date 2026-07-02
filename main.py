from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

# Import pandas library
from matplotlib.pyplot import step
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/StudentsPerformance.csv")

# Display first 5 rows
print(df.head())

# Total rows and columns
print("Shape of Dataset:", df.shape)

# Column names
print("\nColumn Names:")
print(df.columns)

# Dataset information
print("\nDataset Information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove duplicates (if any)
df = df.drop_duplicates()

print("\nDataset Shape after removing duplicates:")
print(df.shape)


#step 4
# Average Marks
print("\nAverage Marks:")

print("Math Average:", df["math score"].mean())
print("Reading Average:", df["reading score"].mean())
print("Writing Average:", df["writing score"].mean())


#step 5

# Create Total Marks column
df["Total Marks"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
)

print("\nFirst 5 Students with Total Marks:")
print(df[["math score", "reading score", "writing score", "Total Marks"]].head())



#step 6
# Top 5 Students
top_students = df.sort_values(by="Total Marks", ascending=False)

print("\nTop 5 Students:")
print(top_students.head())


#step 8
# Math Score Distribution

plt.figure(figsize=(8,5))
plt.hist(df["math score"], bins=10)

plt.title("Math Score Distribution")
plt.xlabel("Math Score")
plt.ylabel("Number of Students")

plt.show()

#step 9

# Reading vs Writing Scatter Plot

plt.figure(figsize=(8,5))

plt.scatter(df["reading score"], df["writing score"])

plt.title("Reading vs Writing Score")
plt.xlabel("Reading Score")
plt.ylabel("Writing Score")

plt.show()


#step 10
# Correlation Heatmap

plt.figure(figsize=(6,4))

sns.heatmap(
    df[["math score","reading score","writing score"]].corr(),
    annot=True,
    cmap="Blues"
)

plt.title("Correlation Heatmap")

plt.show()


#step 11
average_scores = [
    df["math score"].mean(),
    df["reading score"].mean(),
    df["writing score"].mean()
]

subjects = ["Math", "Reading", "Writing"]

plt.figure(figsize=(7,5))

plt.bar(subjects, average_scores)

plt.title("Average Marks")

plt.xlabel("Subjects")
plt.ylabel("Average Score")

plt.show()


# Features
X = df[["reading score", "writing score"]]

# Target
y = df["math score"]

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Linear Regression

lr = LinearRegression()

lr.fit(X_train, y_train)

prediction = lr.predict(X_test)

accuracy = r2_score(y_test, prediction)

print("Linear Regression Accuracy:", accuracy)

# Decision Tree

dt = DecisionTreeRegressor(random_state=42)

dt.fit(X_train, y_train)

prediction2 = dt.predict(X_test)

accuracy2 = r2_score(y_test, prediction2)

print("Decision Tree Accuracy:", accuracy2)


import pandas as pd

reading = 85
writing = 90

new_student = pd.DataFrame({
    "reading score": [reading],
    "writing score": [writing]
})

result = lr.predict(new_student)

print("Predicted Math Score:", result[0])


import joblib

# Save Linear Regression Model
joblib.dump(lr, "models/student_model.pkl")

print("Model saved successfully!")