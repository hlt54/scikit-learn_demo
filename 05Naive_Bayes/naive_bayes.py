from sklearn import datasets

iris = datasets.load_iris()
from sklearn.naive_bayes import GaussianNB

gnb = GaussianNB()
y_pred = gnb.fit(iris.data, iris.target).predict(iris.data)
print("总共 %d 个样本中，错误标注的点数为：%d"
      % (iris.data.shape[0], (iris.target != y_pred).sum()))
