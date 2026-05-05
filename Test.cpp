#include <bits/stdc++.h>
using namespace std;

// -------------------- Utility --------------------
vector<vector<double>> X;
vector<int> y;

void loadCSV(string filename) {
    ifstream file(filename);
    string line;
    
    while (getline(file, line)) {
        stringstream ss(line);
        string val;
        vector<double> row;
        
        while (getline(ss, val, ',')) {
            row.push_back(stod(val));
        }
        
        y.push_back((int)row.back());
        row.pop_back();
        X.push_back(row);
    }
}

double accuracy(vector<int>& pred, vector<int>& actual) {
    int correct = 0;
    for (int i = 0; i < pred.size(); i++)
        if (pred[i] == actual[i]) correct++;
    return (double)correct / pred.size();
}

// -------------------- Train-Test Split --------------------
void trainTestSplit(double ratio,
                    vector<vector<double>>& X_train,
                    vector<vector<double>>& X_test,
                    vector<int>& y_train,
                    vector<int>& y_test) {
    
    int n = X.size();
    int train_size = n * ratio;
    
    for (int i = 0; i < n; i++) {
        if (i < train_size) {
            X_train.push_back(X[i]);
            y_train.push_back(y[i]);
        } else {
            X_test.push_back(X[i]);
            y_test.push_back(y[i]);
        }
    }
}

// -------------------- Linear Regression --------------------
vector<int> linearRegression(vector<vector<double>>& X_train, vector<int>& y_train,
                             vector<vector<double>>& X_test) {
    int m = X_train.size(), n = X_train[0].size();
    vector<double> w(n, 0);
    double lr = 0.01;

    for (int epoch = 0; epoch < 500; epoch++) {
        for (int i = 0; i < m; i++) {
            double pred = 0;
            for (int j = 0; j < n; j++)
                pred += w[j] * X_train[i][j];

            double error = pred - y_train[i];
            for (int j = 0; j < n; j++)
                w[j] -= lr * error * X_train[i][j];
        }
    }

    vector<int> preds;
    for (auto& x : X_test) {
        double pred = 0;
        for (int j = 0; j < n; j++)
            pred += w[j] * x[j];
        preds.push_back(pred > 0.5 ? 1 : 0);
    }
    return preds;
}

// -------------------- Logistic Regression --------------------
double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

vector<int> logisticRegression(vector<vector<double>>& X_train, vector<int>& y_train,
                               vector<vector<double>>& X_test) {
    int m = X_train.size(), n = X_train[0].size();
    vector<double> w(n, 0);
    double lr = 0.01;

    for (int epoch = 0; epoch < 500; epoch++) {
        for (int i = 0; i < m; i++) {
            double z = 0;
            for (int j = 0; j < n; j++)
                z += w[j] * X_train[i][j];

            double pred = sigmoid(z);
            double error = pred - y_train[i];

            for (int j = 0; j < n; j++)
                w[j] -= lr * error * X_train[i][j];
        }
    }

    vector<int> preds;
    for (auto& x : X_test) {
        double z = 0;
        for (int j = 0; j < n; j++)
            z += w[j] * x[j];
        preds.push_back(sigmoid(z) > 0.5 ? 1 : 0);
    }
    return preds;
}

// -------------------- KNN --------------------
double distance(vector<double>& a, vector<double>& b) {
    double sum = 0;
    for (int i = 0; i < a.size(); i++)
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    return sqrt(sum);
}

vector<int> knn(vector<vector<double>>& X_train, vector<int>& y_train,
                vector<vector<double>>& X_test, int k = 3) {

    vector<int> preds;

    for (auto& test : X_test) {
        vector<pair<double, int>> dist;

        for (int i = 0; i < X_train.size(); i++) {
            dist.push_back({distance(test, X_train[i]), y_train[i]});
        }

        sort(dist.begin(), dist.end());

        int count1 = 0;
        for (int i = 0; i < k; i++)
            count1 += dist[i].second;

        preds.push_back(count1 > k / 2 ? 1 : 0);
    }

    return preds;
}

// -------------------- SVM (Linear SGD) --------------------
vector<int> svm(vector<vector<double>>& X_train, vector<int>& y_train,
                vector<vector<double>>& X_test) {

    int m = X_train.size(), n = X_train[0].size();
    vector<double> w(n, 0);
    double lr = 0.01, lambda = 0.01;

    for (int epoch = 0; epoch < 500; epoch++) {
        for (int i = 0; i < m; i++) {
            int label = y_train[i] == 1 ? 1 : -1;

            double dot = 0;
            for (int j = 0; j < n; j++)
                dot += w[j] * X_train[i][j];

            if (label * dot < 1) {
                for (int j = 0; j < n; j++)
                    w[j] += lr * (label * X_train[i][j] - 2 * lambda * w[j]);
            } else {
                for (int j = 0; j < n; j++)
                    w[j] += lr * (-2 * lambda * w[j]);
            }
        }
    }

    vector<int> preds;
    for (auto& x : X_test) {
        double dot = 0;
        for (int j = 0; j < n; j++)
            dot += w[j] * x[j];
        preds.push_back(dot >= 0 ? 1 : 0);
    }

    return preds;
}

// -------------------- Decision Tree (Stump) --------------------
vector<int> decisionTree(vector<vector<double>>& X_train, vector<int>& y_train,
                         vector<vector<double>>& X_test) {

    int best_feature = 0;
    double best_thresh = 0;
    double best_acc = 0;

    int n = X_train[0].size();

    for (int f = 0; f < n; f++) {
        for (int i = 0; i < X_train.size(); i++) {
            double thresh = X_train[i][f];
            int correct = 0;

            for (int j = 0; j < X_train.size(); j++) {
                int pred = X_train[j][f] > thresh ? 1 : 0;
                if (pred == y_train[j]) correct++;
            }

            double acc = (double)correct / X_train.size();
            if (acc > best_acc) {
                best_acc = acc;
                best_feature = f;
                best_thresh = thresh;
            }
        }
    }

    vector<int> preds;
    for (auto& x : X_test)
        preds.push_back(x[best_feature] > best_thresh ? 1 : 0);

    return preds;
}

// -------------------- MAIN --------------------
int main() {
    loadCSV("data.csv");

    vector<vector<double>> X_train, X_test;
    vector<int> y_train, y_test;

    trainTestSplit(0.8, X_train, X_test, y_train, y_test);

    auto pred_lr = linearRegression(X_train, y_train, X_test);
    auto pred_log = logisticRegression(X_train, y_train, X_test);
    auto pred_knn = knn(X_train, y_train, X_test);
    auto pred_svm = svm(X_train, y_train, X_test);
    auto pred_dt = decisionTree(X_train, y_train, X_test);

    cout << "Linear Regression Accuracy: " << accuracy(pred_lr, y_test) << endl;
    cout << "Logistic Regression Accuracy: " << accuracy(pred_log, y_test) << endl;
    cout << "KNN Accuracy: " << accuracy(pred_knn, y_test) << endl;
    cout << "SVM Accuracy: " << accuracy(pred_svm, y_test) << endl;
    cout << "Decision Tree Accuracy: " << accuracy(pred_dt, y_test) << endl;

    return 0;
}