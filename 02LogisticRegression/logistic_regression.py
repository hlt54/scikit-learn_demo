import numpy as np
import urllib.request
from sklearn import preprocessing
from sklearn import metrics
from sklearn.linear_model import LogisticRegression

# 加载数据
url = "http://archive.ics.uci.edu/ml/machine-learning-databases/pima-indians-diabetes/pima-indians-diabetes.data"
raw_data = urllib.request.urlopen(url)
# 把CSV文件转化为numpy matrix
dataset = np.loadtxt(raw_data, delimiter=",")
# 训练集和结果
x = dataset[:, 0:7]
y = dataset[:, 8]
# 数据归一化
normalized_x = preprocessing.normalize(x)
# 逻辑回归
model = LogisticRegression()

model.fit(normalized_x, y)

# 预测
expected = y
predicted = model.predict(normalized_x)

# 模型拟合概述
report = metrics.classification_report(
    expected, predicted, target_names=['无糖尿病', '有糖尿病']
)
report = (
    report.replace('precision', '精确率')
    .replace('recall', '召回率')
    .replace('f1-score', 'F1分数')
    .replace('support', '支持数')
    .replace('accuracy', '准确率')
    .replace('macro avg', '宏平均')
    .replace('weighted avg', '加权平均')
)
print(report)
print('混淆矩阵：')
print(metrics.confusion_matrix(expected, predicted))
