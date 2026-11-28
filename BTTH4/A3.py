import os
import numpy as np
from PIL import Image

IMG_SIZE = 512
DATA_DIR = "chest_xray"      
CLASSES = [("NORMAL", -1), ("PNEUMONIA", 1)]   

def load_folder(folder):
    # Liệt kê tất cả file ảnh và nhãn của chúng
    files, labels = [], []
    for name, label in CLASSES:
        path = os.path.join(folder, name)
        for f in os.listdir(path):
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                files.append(os.path.join(path, f))
                labels.append(label)

    n = len(files)
    d = IMG_SIZE * IMG_SIZE
    X = np.zeros((n, d), dtype=np.float32)
    y = np.array(labels)

    for i in range(n):
        img = Image.open(files[i]).convert("L")       
        img = img.resize((IMG_SIZE, IMG_SIZE))        
        x = np.array(img, dtype=np.float32).flatten() / 255.0
        X[i] = x
    return X, y


def standardize(X_train, X_test):
    d = X_train.shape[1]
    mean = X_train.mean(axis=0)

    std = np.zeros(d, dtype=np.float32)
    step = 10000                                   
    for start in range(0, d, step):
        std[start:start + step] = X_train[:, start:start + step].std(axis=0)
    std = std + 1e-6

    scale = np.sqrt(d)
    X_train -= mean
    X_train /= std
    X_train /= scale
    X_test -= mean
    X_test /= std
    X_test /= scale
    return X_train, X_test

def train_svm_sgd(X, y, C=10.0, lr=0.1, epochs=20):
    n, d = X.shape
    y = y.astype(np.float32)
    C = np.float32(C)
    w = np.zeros(d, dtype=np.float32)
    b = np.float32(0.0)

    for epoch in range(epochs):
        eta = np.float32(lr / (1 + epoch))    
        order = np.random.permutation(n)       

        for i in order:
            margin = y[i] * (np.dot(w, X[i]) + b)

            if margin >= 1:                   
                grad_w = w
                grad_b = np.float32(0.0)
            else:                              
                grad_w = w - C * y[i] * X[i]
                grad_b = -C * y[i]

            w = w - eta * grad_w
            b = b - eta * grad_b

        margins = y * (X @ w + b)
        hinge = np.maximum(0, 1 - margins)
        J = 0.5 * np.dot(w, w) + C * np.mean(hinge)
        print("epoch", epoch + 1, "- J =", round(float(J), 4))

    return w, b

def predict(X, w, b):
    scores = X @ w.astype(np.float32) + b
    return np.where(scores >= 0, 1, -1)


def evaluate(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == -1))
    fn = np.sum((y_pred == -1) & (y_true == 1))

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return precision, recall, f1

if __name__ == "__main__":
    np.random.seed(0)
    X_train, y_train = load_folder(os.path.join(DATA_DIR, "train"))
    X_test, y_test = load_folder(os.path.join(DATA_DIR, "test"))
    X_train, X_test = standardize(X_train, X_test)

    w, b = train_svm_sgd(X_train, y_train, C=10.0, lr=0.1, epochs=20)

    p, r, f1 = evaluate(y_test, predict(X_test, w, b))
    print("SGD SVM  -> Precision:", round(float(p), 4),
          "Recall:", round(float(r), 4), "F1:", round(float(f1), 4))
