import os
import time
import numpy as np
from sklearn.svm import SVC

from A3 import DATA_DIR, load_folder, standardize, train_svm_sgd, predict, evaluate

np.random.seed(0)
X_train, y_train = load_folder(os.path.join(DATA_DIR, "train"))
X_test, y_test = load_folder(os.path.join(DATA_DIR, "test"))
X_train, X_test = standardize(X_train, X_test)
n = len(X_train)

C_mine = 10.0

t = time.time()
w, b = train_svm_sgd(X_train, y_train, C=C_mine, lr=0.1, epochs=20)
time_mine = time.time() - t
p1, r1, f1_1 = evaluate(y_test, predict(X_test, w, b))

t = time.time()
K_train = X_train @ X_train.T         
K_test = X_test @ X_train.T          
model = SVC(kernel="precomputed", C=C_mine / n)
model.fit(K_train, y_train)
time_lib = time.time() - t
p2, r2, f1_2 = evaluate(y_test, model.predict(K_test))

print()
print("Model          Precision  Recall   F1       Time(s)")
print("SGD (tu cai)   %.4f     %.4f   %.4f   %.1f" % (p1, r1, f1_1, time_mine))
print("sklearn SVC    %.4f     %.4f   %.4f   %.1f" % (p2, r2, f1_2, time_lib))
