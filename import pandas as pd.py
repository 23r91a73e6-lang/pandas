import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
#step1:create the dataset
data={'age':[25,30,22,40,35],
'salary':[50000,54000,58000,61000,59000],
}
df=pd.DataFrame(data)
print("orginal data:\n",df)
#step2:split data into features(x)and target(y)
x=df[['age']]
y=df['salary']
model=LinearRegression()
model.fit(x,y)
print("\n slope(coefficient):",model.coef_[0])
print("intercept:",model.intercept_)
predicted_salary=model.predict(x)
plt.scatter(df['age'],df['salary'],color='blue',label='redression line')
plt.xlabel('age')
plt.ylabel('salary')
plt.title('linear regression:age vs salary')
plt.legend()
plt.grid(True)
plt.show()