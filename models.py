# models.py
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import accuracy_score
import numpy as np

def knn_regression(X_train, y_train, X_test, k=5):
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train)
    return model.predict(X_test)

def knn_classification(X_train, y_train, X_test, k=5):
    median = np.median(y_train)
    y_train_bin = (y_train > median).astype(int)
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train_bin)
    y_pred_prob = model.predict(X_test)
    return (y_pred_prob > 0.5).astype(int), median

def decision_tree_classification(X_train, y_train, X_test, y_test, max_depth=20):
    median = np.median(y_train)
    y_train_bin = (y_train > median).astype(int)
    y_test_bin = (y_test > median).astype(int)
    best_acc = 0
    best_depth = 1
    acc_list = []

    for d in range(1, max_depth+1):
        model = DecisionTreeClassifier(max_depth=d, random_state=42)
        model.fit(X_train, y_train_bin)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test_bin, preds)
        acc_list.append(acc)
        if acc > best_acc:
            best_acc = acc
            best_depth = d

    best_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
    best_model.fit(X_train, y_train_bin)
    final_preds = best_model.predict(X_test)
    final_acc = accuracy_score(y_test_bin, final_preds)

    return best_model, final_preds, final_acc, best_depth, acc_list

def decision_tree_regression(X_train, y_train, X_test):
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, preds

def mlp_regression(X_train, y_train, X_test):
    model = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, preds

def mlp_classification(X_train, y_train, X_test, y_test):
    median = np.median(y_train)
    y_train_bin = (y_train > median).astype(int)
    y_test_bin = (y_test > median).astype(int)
    model = MLPClassifier(hidden_layer_sizes=(64, 64), activation='relu', max_iter=1000, random_state=42)
    model.fit(X_train, y_train_bin)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test_bin, preds)
    return model, preds, acc
