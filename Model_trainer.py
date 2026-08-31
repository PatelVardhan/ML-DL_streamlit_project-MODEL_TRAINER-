import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, silhouette_score
)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

st.set_page_config(page_title="Model Trainer", layout="wide")
st.title("🤖 Model Trainer")

# -----------------------------
# Helpers
# -----------------------------

def safe_read(uploaded_file) -> pd.DataFrame:
    try:
        name = uploaded_file.name.lower()
        if name.endswith('.xlsx') or name.endswith('.xls'):
            return pd.read_excel(uploaded_file)
        elif name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        elif name.endswith('.dat'):
            return pd.read_csv(uploaded_file, sep=None, engine='python')
        else:
            raise ValueError("Unsupported file type. Use .csv, .dat, or .xlsx")
    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()


def build_supervised_pipeline(problem_type: str, model_choice: str, hp: dict, X: pd.DataFrame):
    """Return a Pipeline with proper preprocessing to avoid leakage.
    - Numeric: optional scaling (helpful for linear/SVM/KNN/Elastic)
    - Categorical: OneHotEncoder(handle_unknown='ignore')
    """
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    scale_needed_models = {
        'Linear Regression', 'Ridge Regression', 'Lasso Regression', 'ElasticNet Regression',
        'Support Vector Regressor (SVR)', 'K-Nearest Neighbors Regressor',
        'Logistic Regression', 'Support Vector Classifier (SVC)', 'K-Nearest Neighbors Classifier'
    }

    # Base transformers
    num_steps = []
    if model_choice in scale_needed_models:
        num_steps.append(('scaler', StandardScaler()))

    # Polynomial only for Polynomial Regression (numeric features)
    if model_choice == 'Polynomial Regression':
        degree = hp.get('degree', 2)
        num_steps.insert(0, ('poly', PolynomialFeatures(degree=degree, include_bias=False)))

    num_transformer = Pipeline(steps=num_steps) if num_steps else 'passthrough'

    cat_transformer = OneHotEncoder(handle_unknown='ignore') if len(cat_cols) > 0 else 'passthrough'

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ], remainder='drop'
    )

    # Select estimator
    if problem_type == 'regression':
        if model_choice == 'Linear Regression':
            estimator = LinearRegression()
        elif model_choice == 'Ridge Regression':
            estimator = Ridge(alpha=hp.get('alpha', 1.0), random_state=42)
        elif model_choice == 'Lasso Regression':
            estimator = Lasso(alpha=hp.get('alpha', 1.0), random_state=42)
        elif model_choice == 'ElasticNet Regression':
            estimator = ElasticNet(alpha=hp.get('alpha', 1.0), l1_ratio=hp.get('l1_ratio', 0.5), random_state=42)
        elif model_choice == 'Polynomial Regression':
            estimator = LinearRegression()
        elif model_choice == 'Decision Tree Regressor':
            estimator = DecisionTreeRegressor(max_depth=hp.get('max_depth', None), random_state=42)
        elif model_choice == 'Random Forest Regressor':
            estimator = RandomForestRegressor(n_estimators=hp.get('n_estimators', 100), random_state=42)
        elif model_choice == 'Support Vector Regressor (SVR)':
            estimator = SVR(C=hp.get('C', 1.0), epsilon=hp.get('epsilon', 0.1), kernel=hp.get('kernel', 'rbf'))
        elif model_choice == 'Gradient Boosting Regressor':
            estimator = GradientBoostingRegressor(random_state=42)
        elif model_choice == 'K-Nearest Neighbors Regressor':
            estimator = KNeighborsRegressor(n_neighbors=hp.get('n_neighbors', 5))
        else:
            raise ValueError('Unknown regression model.')
    else:  # classification
        if model_choice == 'Logistic Regression':
            estimator = LogisticRegression(max_iter=1000)
        elif model_choice == 'Decision Tree Classifier':
            estimator = DecisionTreeClassifier(max_depth=hp.get('max_depth', None), random_state=42)
        elif model_choice == 'Random Forest Classifier':
            estimator = RandomForestClassifier(n_estimators=hp.get('n_estimators', 100), random_state=42)
        elif model_choice == 'Support Vector Classifier (SVC)':
            estimator = SVC(probability=True, C=hp.get('C', 1.0), kernel=hp.get('kernel', 'rbf'))
        elif model_choice == 'Gradient Boosting Classifier':
            estimator = GradientBoostingClassifier(random_state=42)
        elif model_choice == 'K-Nearest Neighbors Classifier':
            estimator = KNeighborsClassifier(n_neighbors=hp.get('n_neighbors', 5))
        else:
            raise ValueError('Unknown classification model.')

    pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', estimator)])
    return pipe


# -----------------------------
# File uploader
# -----------------------------
uploaded_file = st.file_uploader("Upload your dataset (.csv, .dat, .xlsx)", type=["csv", "dat", "xlsx"])

if uploaded_file is not None:
    df = safe_read(uploaded_file)

    st.subheader("📄 Data Preview")
    st.write(df.head())

    # 🧹 Remove unwanted columns
    st.subheader("🧹 Remove Unwanted Columns")
    cols_to_remove = st.multiselect("Select columns to remove from the dataset", df.columns)
    if cols_to_remove:
        df = df.drop(columns=cols_to_remove)
        st.info(f"Removed columns: {', '.join(cols_to_remove)}")

    # 🔧 Missing value handling
    st.subheader("⚡ Handle Missing Values")
    missing_strategy = st.selectbox(
        "Choose Missing Value Strategy",
        ["None", "Drop Rows", "Fill with Mean", "Fill with Median", "Fill with Mode", "Forward Fill", "Backward Fill"]
    )

    if missing_strategy != "None":
        if missing_strategy == "Drop Rows":
            df = df.dropna()
        elif missing_strategy == "Fill with Mean":
            df = df.fillna(df.mean(numeric_only=True))
        elif missing_strategy == "Fill with Median":
            df = df.fillna(df.median(numeric_only=True))
        elif missing_strategy == "Fill with Mode":
            df = df.fillna(df.mode().iloc[0])
        elif missing_strategy == "Forward Fill":
            df = df.fillna(method='ffill')
        elif missing_strategy == "Backward Fill":
            df = df.fillna(method='bfill')
        st.success(f"Missing values handled using **{missing_strategy}** strategy.")

    # Info + download cleaned
    st.subheader("📊 Dataset Information")
    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    with st.expander("Show missing values by column"):
        st.write(df.isnull().sum())
    st.subheader("📈 Summary Statistics")
    st.write(df.describe(include='all'))

    st.download_button("📥 Download Cleaned Dataset", df.to_csv(index=False).encode('utf-8'), "cleaned_dataset.csv")

    # -----------------------------
    # EDA (Tabs with sampling for scalability)
    # -----------------------------
    st.subheader("🔍 Exploratory Data Analysis")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Distribution", "Count", "Scatter", "Pair", "Heatmap"])

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    with tab1:
        cols_selected = st.multiselect("Select numeric columns for Distribution Plot", num_cols)
        sample_df = df[cols_selected].dropna().sample(min(len(df), 5000), random_state=42) if len(df) > 5000 else df
        for col in cols_selected:
            fig, ax = plt.subplots()
            sns.histplot(sample_df[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")
            st.pyplot(fig)

    with tab2:
        if cat_cols:
            cols_selected = st.multiselect("Select categorical columns for Count Plot", cat_cols)
            for col in cols_selected:
                fig, ax = plt.subplots()
                sns.countplot(y=df[col], order=df[col].value_counts().index, ax=ax)
                ax.set_title(f"Count Plot of {col}")
                st.pyplot(fig)
        else:
            st.info("No categorical columns detected.")

    with tab3:
        if len(num_cols) >= 2:
            x_choice = st.selectbox("Select X-axis (numeric)", num_cols, key="scatter_x")
            y_choices = st.multiselect("Select Y-axis columns (numeric)", [c for c in num_cols if c != x_choice])
            plot_sample = df[[x_choice] + y_choices].dropna().sample(min(len(df), 5000), random_state=42) if len(df) > 5000 else df
            for y_choice in y_choices:
                fig, ax = plt.subplots()
                sns.scatterplot(x=plot_sample[x_choice], y=plot_sample[y_choice], ax=ax)
                ax.set_title(f"{x_choice} vs {y_choice}")
                st.pyplot(fig)
        else:
            st.info("Need at least 2 numeric columns for scatter plots.")

    with tab4:
        if len(num_cols) > 1:
            default_cols = num_cols[:6] if len(num_cols) > 6 else num_cols
            selected_cols = st.multiselect("Select numeric columns for Pair Plot", num_cols, default=default_cols)
            if selected_cols:
                pair_sample = df[selected_cols].dropna().sample(min(len(df), 1000), random_state=42) if len(df) > 1000 else df[selected_cols].dropna()
                fig = sns.pairplot(pair_sample)
                st.pyplot(fig.figure)
        else:
            st.info("Not enough numeric columns for pair plot.")

    with tab5:
        if len(num_cols) > 1:
            default_cols = num_cols[:10] if len(num_cols) > 10 else num_cols
            selected_cols = st.multiselect("Select numeric columns for Heatmap", num_cols, default=default_cols)
            if selected_cols:
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(df[selected_cols].corr(), annot=True, cmap="coolwarm")
                st.pyplot(fig)
        else:
            st.info("Not enough numeric columns for heatmap.")

    st.markdown("---")

    # -----------------------------
    # Training section
    # -----------------------------
    learning_type = st.radio("📚 Choose Learning Type", ["Supervised", "Unsupervised"], horizontal=True)

    # Hyperparameters placeholders
    hp = {}

    if learning_type == "Supervised":
        target_column = st.selectbox("🎯 Select Target Column", df.columns)

        # Determine problem type
        problem_type = "classification" if (df[target_column].dtype == 'object' or df[target_column].nunique() <= 10) else "regression"
        st.info(f"Detected problem type: **{problem_type.title()}**")

        # Model choice + hyperparameters
        if problem_type == "regression":
            model_choice = st.selectbox("Choose Model", [
                "Linear Regression", "Ridge Regression", "Lasso Regression", "ElasticNet Regression", "Polynomial Regression",
                "Decision Tree Regressor", "Random Forest Regressor", "Support Vector Regressor (SVR)",
                "Gradient Boosting Regressor", "K-Nearest Neighbors Regressor"
            ])

            if model_choice in {"Ridge Regression", "Lasso Regression", "ElasticNet Regression"}:
                hp['alpha'] = st.slider("Alpha", 0.01, 10.0, 1.0)
            if model_choice == "ElasticNet Regression":
                hp['l1_ratio'] = st.slider("L1 Ratio", 0.0, 1.0, 0.5)
            if model_choice == "Decision Tree Regressor":
                hp['max_depth'] = st.slider("Max Depth", 1, 30, 10)
            if model_choice == "Random Forest Regressor":
                hp['n_estimators'] = st.slider("Number of Trees", 10, 500, 200, step=10)
            if model_choice == "Support Vector Regressor (SVR)":
                hp['C'] = st.slider("C", 0.1, 10.0, 1.0)
                hp['epsilon'] = st.slider("Epsilon", 0.0, 1.0, 0.1)
                hp['kernel'] = st.selectbox("Kernel", ['rbf', 'linear', 'poly', 'sigmoid'])
            if model_choice == "K-Nearest Neighbors Regressor":
                hp['n_neighbors'] = st.slider("Number of Neighbors", 1, 50, 5)
            if model_choice == "Polynomial Regression":
                hp['degree'] = st.slider("Polynomial Degree", 2, 5, 2)

        else:
            model_choice = st.selectbox("Choose Model", [
                "Logistic Regression", "Decision Tree Classifier", "Random Forest Classifier",
                "Support Vector Classifier (SVC)", "Gradient Boosting Classifier", "K-Nearest Neighbors Classifier"
            ])

            if model_choice == "Decision Tree Classifier":
                hp['max_depth'] = st.slider("Max Depth", 1, 30, 10)
            if model_choice == "Random Forest Classifier":
                hp['n_estimators'] = st.slider("Number of Trees", 10, 500, 200, step=10)
            if model_choice == "Support Vector Classifier (SVC)":
                hp['C'] = st.slider("C", 0.1, 10.0, 1.0)
                hp['kernel'] = st.selectbox("Kernel", ['rbf', 'linear', 'poly', 'sigmoid'])
            if model_choice == "K-Nearest Neighbors Classifier":
                hp['n_neighbors'] = st.slider("Number of Neighbors", 1, 50, 5)

    else:
        model_choice = st.selectbox("Choose Model", [
            "KMeans Clustering (Auto Detect Clusters)", "Agglomerative Clustering",
            "DBSCAN Clustering", "PCA (Dimensionality Reduction)", "Hierarchical Clustering (Dendrogram)"
        ])

    model_name = st.text_input("Enter Model Name (without extension)", value="my_model")

    if st.button("🚀 Train Model"):
        progress = st.progress(0)
        try:
            if learning_type == "Supervised":
                X = df.drop(columns=[target_column])
                y = df[target_column]

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                pipe = build_supervised_pipeline(problem_type, model_choice, hp, X)
                pipe.fit(X_train, y_train)
                y_pred = pipe.predict(X_test)
                progress.progress(60)

                if problem_type == "regression":
                    mse = mean_squared_error(y_test, y_pred)
                    rmse = np.sqrt(mse)
                    mae = mean_absolute_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    st.success(f"{model_choice} trained successfully ✅")
                    st.write(f"**MSE:** {mse:.4f}")
                    st.write(f"**RMSE:** {rmse:.4f}")
                    st.write(f"**MAE:** {mae:.4f}")
                    st.write(f"**R²:** {r2:.4f}")
                else:
                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                    st.success(f"{model_choice} trained successfully ✅")
                    st.write(f"**Accuracy:** {acc:.4f}")
                    st.write(f"**Precision:** {prec:.4f}")
                    st.write(f"**Recall:** {rec:.4f}")
                    st.write(f"**F1:** {f1:.4f}")

                    # Confusion Matrix
                    labels = sorted(y_test.unique().tolist())
                    cm = confusion_matrix(y_test, y_pred, labels=labels)
                    fig, ax = plt.subplots()
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                                xticklabels=labels, yticklabels=labels)
                    ax.set_title("Confusion Matrix")
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    st.pyplot(fig)

                    # ROC (binary only, needs predict_proba or decision_function)
                    try:
                        if len(np.unique(y_test)) == 2:
                            if hasattr(pipe, 'predict_proba') or hasattr(pipe.named_steps['model'], 'predict_proba'):
                                y_prob = pipe.predict_proba(X_test)[:, 1]
                            elif hasattr(pipe, 'decision_function') or hasattr(pipe.named_steps['model'], 'decision_function'):
                                y_prob = pipe.decision_function(X_test)
                            else:
                                y_prob = None
                            if y_prob is not None:
                                fpr, tpr, _ = roc_curve(y_test, y_prob)
                                roc_auc = auc(fpr, tpr)
                                fig, ax = plt.subplots()
                                ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
                                ax.plot([0, 1], [0, 1], linestyle='--')
                                ax.set_xlabel("False Positive Rate")
                                ax.set_ylabel("True Positive Rate")
                                ax.legend()
                                st.pyplot(fig)
                    except Exception as e:
                        st.warning(f"ROC not displayed: {e}")

                progress.progress(85)

                # Save model
                filename = model_name + ".pkl"
                joblib.dump(pipe, filename)
                with open(filename, "rb") as f:
                    st.download_button("📥 Download Model", data=f, file_name=filename)

                progress.progress(100)

            else:  # Unsupervised
                X = pd.get_dummies(df, drop_first=True)

                if model_choice == "KMeans Clustering (Auto Detect Clusters)":
                    best_score = -1
                    best_k = 2
                    for k in range(2, min(11, len(X))):
                        kmeans = KMeans(n_clusters=k, random_state=42)
                        labels = kmeans.fit_predict(X)
                        score = silhouette_score(X, labels)
                        if score > best_score:
                            best_score, best_k = score, k
                    model = KMeans(n_clusters=best_k, random_state=42)
                    labels = model.fit_predict(X)
                    st.success(f"KMeans trained ✅ Best k = {best_k}")
                    st.write(f"**Best Silhouette Score:** {best_score:.4f}")

                    # 2D visualization via PCA
                    pca = PCA(n_components=2)
                    components = pca.fit_transform(X)
                    fig, ax = plt.subplots()
                    sc = ax.scatter(components[:, 0], components[:, 1], c=labels, cmap='viridis')
                    ax.set_title("Clusters (PCA 2D)")
                    st.pyplot(fig)

                elif model_choice == "Agglomerative Clustering":
                    n_clusters = st.slider("Number of clusters", 2, 10, 3)
                    model = AgglomerativeClustering(n_clusters=n_clusters)
                    labels = model.fit_predict(X)
                    score = silhouette_score(X, labels)
                    st.success(f"Agglomerative Clustering trained ✅ with {n_clusters} clusters")
                    st.write(f"**Silhouette Score:** {score:.4f}")

                elif model_choice == "DBSCAN Clustering":
                    eps = st.slider("eps", 0.1, 10.0, 0.5)
                    min_samples = st.slider("min_samples", 2, 50, 5)
                    model = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = model.fit_predict(X)
                    clusters = len(set(labels)) - (1 if -1 in labels else 0)
                    st.success("DBSCAN trained ✅")
                    st.write(f"**Clusters found:** {clusters}")

                elif model_choice == "PCA (Dimensionality Reduction)":
                    n_comp = st.slider("Components", 2, min(10, X.shape[1]), 2)
                    model = PCA(n_components=n_comp)
                    components = model.fit_transform(StandardScaler().fit_transform(X))
                    st.success("PCA completed ✅")
                    st.write("**Explained Variance Ratio:**", model.explained_variance_ratio_)
                    fig, ax = plt.subplots()
                    ax.scatter(components[:, 0], components[:, 1])
                    ax.set_xlabel("PC1")
                    ax.set_ylabel("PC2")
                    ax.set_title("PCA 2D Projection")
                    st.pyplot(fig)

                elif model_choice == "Hierarchical Clustering (Dendrogram)":
                    linked = linkage(X, method='ward')
                    fig, ax = plt.subplots(figsize=(10, 5))
                    dendrogram(linked, truncate_mode='level', p=5, ax=ax)
                    ax.set_title("Hierarchical Clustering Dendrogram")
                    st.pyplot(fig)

                    n_clusters = st.slider("Select number of clusters", 2, 10, 3)
                    model = AgglomerativeClustering(n_clusters=n_clusters)
                    labels = model.fit_predict(X)
                    st.success(f"Hierarchical Clustering trained ✅ with {n_clusters} clusters")

                # Save unsupervised model (if available)
                if 'model' in locals():
                    filename = model_name + ".pkl"
                    joblib.dump(model, filename)
                    with open(filename, "rb") as f:
                        st.download_button("📥 Download Model", data=f, file_name=filename)

                progress.progress(100)

        except Exception as e:
            st.error("An error occurred during training.")
            st.exception(e)
