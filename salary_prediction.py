## load the data set
import pandas as pd

df = pd.read_csv("Salary_dataset.csv")

print(df.head())
##preapre the features
X = df[['YearsExperience']]
y = df['Salary']
## split the data into training and testing set
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
## train the linear regression model
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
## make predictions
predictions = model.predict(X_test)

print(predictions)
## evaluate the MSE model
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)
##VISUALIZATION
import matplotlib.pyplot as plt

plt.scatter(X, y)

plt.plot(
    X,
    model.predict(X),
    color='red'
)

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction using Linear Regression")

plt.savefig("salary_plot.png")
print("Saved plot to salary_plot.png")
##PREDICT SALARY
experience = float(input("Enter years of experience: "))

salary = model.predict([[experience]])

print("Predicted Salary:", salary[0])
