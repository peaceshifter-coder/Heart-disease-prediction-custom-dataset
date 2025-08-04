import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from io import StringIO
import joblib

# Page config
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Title
st.title("❤️ Heart Disease Prediction with Custom Dataset")
st.markdown("""
This application allows you to:
1. Upload your own dataset for heart disease prediction
2. Explore and preprocess the data
3. Encode categorical features
4. Train a logistic regression model
5. Make predictions on new data
""")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'target_col' not in st.session_state:
    st.session_state.target_col = None

# File upload section
st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    # Read the uploaded file
    bytes_data = uploaded_file.getvalue()
    stringio = StringIO(bytes_data.decode("utf-8"))
    st.session_state.df = pd.read_csv(stringio)
    
    # Show dataset info
    st.subheader("Uploaded Dataset Preview")
    st.write(f"Shape: {st.session_state.df.shape[0]} rows, {st.session_state.df.shape[1]} columns")
    st.dataframe(st.session_state.df.head())
    
    # Show basic statistics
    st.subheader("Dataset Statistics")
    st.write(st.session_state.df.describe(include='all'))
    
    # Show missing values
    st.subheader("Missing Values")
    missing = st.session_state.df.isnull().sum().reset_index()
    missing.columns = ['Feature', 'Missing Count']
    st.dataframe(missing)
    
    
    
    # Select target and features
    st.sidebar.header("2. Select Target and Features")
    
    if st.session_state.df is not None:
        st.session_state.target_col = st.sidebar.selectbox(
            "Select target variable (heart disease status):",
            st.session_state.df.columns
        )
        
        # Convert target to binary
        if st.sidebar.checkbox("Convert target to binary (0/1)"):
            st.session_state.df[st.session_state.target_col] = st.session_state.df[st.session_state.target_col].apply(
                lambda x: 1 if x > 0 else 0
            )
        
        # Feature selection
        feature_cols = st.sidebar.multiselect(
            "Select features for the model:",
            [col for col in st.session_state.df.columns if col != st.session_state.target_col],
            default=[col for col in st.session_state.df.columns if col != st.session_state.target_col]
        )
        
        # Identify categorical features
        st.sidebar.header("3. Feature Encoding")
        st.sidebar.markdown("Select categorical features for encoding:")
        
        categorical_features = st.sidebar.multiselect(
            "Categorical features:",
            feature_cols,
            help="Select features that represent categories rather than numerical values"
        )
        
        # Encoding method selection
        encoding_method = st.sidebar.selectbox(
            "Encoding method for categorical features:",
            ["One-Hot Encoding", "Label Encoding"]
        )
        
        # Train/test split
        test_size = st.sidebar.slider("Test Size (%)", 10, 50, 20) / 100
        
        # Model training
        st.sidebar.header("4. Train Model")
        if st.sidebar.button("Train Logistic Regression Model"):
            # Prepare data
            X = st.session_state.df[feature_cols]
            y = st.session_state.df[st.session_state.target_col]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Create preprocessing pipeline
            numerical_features = [col for col in feature_cols if col not in categorical_features]
            
            # Create transformers
            numerical_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler())
            ])
            
            # Create categorical transformer based on selected method
            if encoding_method == "One-Hot Encoding":
                categorical_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('onehot', OneHotEncoder(handle_unknown='ignore'))
                ])
            else:  # Label Encoding
                categorical_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('label', LabelEncoder())
                ])
            
            # Create preprocessor
            preprocessor = ColumnTransformer(
                transformers=[
                    ('num', numerical_transformer, numerical_features),
                    ('cat', categorical_transformer, categorical_features)
                ])
            
            # Create model pipeline
            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', LogisticRegression(max_iter=1000))
            ])
            
            # Train model
            model.fit(X_train, y_train)
            
            # Save model and preprocessor to session state
            st.session_state.model = model
            st.session_state.preprocessor = preprocessor
            
            # Get feature names after preprocessing
            if encoding_method == "One-Hot Encoding":
                # Get one-hot encoded feature names
                cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
                cat_features = cat_encoder.get_feature_names_out(categorical_features)
                st.session_state.feature_names = numerical_features + list(cat_features)
            else:
                st.session_state.feature_names = numerical_features + categorical_features
            
            # Evaluate model
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Show results
            st.success(f"Model trained successfully! Test Accuracy: {accuracy:.2f}")
            
            # Display evaluation metrics
            st.subheader("Model Evaluation")
            st.write(f"**Accuracy:** {accuracy:.4f}")
            
            # Confusion matrix
            st.write("**Confusion Matrix:**")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)
            
            # Classification report
            st.write("**Classification Report:**")
            report = classification_report(y_test, y_pred, output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose())
            
            # Feature importance
            if hasattr(model.named_steps['classifier'], 'coef_'):
                st.write("**Feature Importance:**")
                
                # Get coefficients
                coefficients = model.named_steps['classifier'].coef_[0]
                
                # Create feature importance dataframe
                importance_df = pd.DataFrame({
                    'Feature': st.session_state.feature_names,
                    'Importance': coefficients
                }).sort_values(by='Importance', ascending=False)
                
                fig2, ax2 = plt.subplots(figsize=(10, 6))
                sns.barplot(x='Importance', y='Feature', data=importance_df, ax=ax2)
                ax2.set_title("Feature Importance (Logistic Regression Coefficients)")
                st.pyplot(fig2)
        
        # Prediction section
        st.sidebar.header("6. Make Predictions")
        if st.session_state.model is not None:
            st.subheader("Predict Heart Disease Risk")
            st.markdown("Enter patient information to predict heart disease risk:")
            
            # Create input form for features
            input_data = {}
            
            # Create columns for better organization
            cols = st.columns(2)
            col_counter = 0
            
            for feature in feature_cols:
                current_col = cols[col_counter % 2]
                col_counter += 1
                
                if feature in categorical_features:
                    # For categorical features, show selectbox
                    options = st.session_state.df[feature].dropna().unique()
                    input_data[feature] = current_col.selectbox(
                        f"{feature}",
                        options,
                        index=0 if len(options) > 0 else None
                    )
                else:
                    # For numerical features, show slider
                    min_val = float(st.session_state.df[feature].min())
                    max_val = float(st.session_state.df[feature].max())
                    median_val = float(st.session_state.df[feature].median())
                    
                    input_data[feature] = current_col.slider(
                        f"{feature}",
                        min_val,
                        max_val,
                        median_val
                    )
            
            # Create dataframe from input
            input_df = pd.DataFrame([input_data])
            
            # Show input data
            st.subheader("Patient Data")
            st.dataframe(input_df)
            
            # Make prediction
            if st.button("Predict Heart Disease Risk"):
                # Make prediction
                prediction = st.session_state.model.predict(input_df)
                prediction_proba = st.session_state.model.predict_proba(input_df)
                
                # Display results
                st.subheader("Prediction Result")
                if prediction[0] == 1:
                    st.error("⚠️ High Risk of Heart Disease")
                else:
                    st.success("✅ Low Risk of Heart Disease")
                
                st.write(f"**Probability of Heart Disease:** {prediction_proba[0][1]:.4f}")
                
                # Show probability chart
                fig3, ax3 = plt.subplots()
                ax3.bar(['No Disease', 'Disease'], prediction_proba[0], color=['green', 'red'])
                ax3.set_ylim(0, 1)
                ax3.set_title("Prediction Probabilities")
                ax3.set_ylabel("Probability")
                st.pyplot(fig3)
                
                # Show feature importance for this prediction
                if hasattr(st.session_state.model.named_steps['classifier'], 'coef_'):
                    st.subheader("Feature Contribution to Prediction")
                    
                    # Get coefficients
                    coefficients = st.session_state.model.named_steps['classifier'].coef_[0]
                    
                    # Get preprocessed input
                    preprocessed_input = st.session_state.preprocessor.transform(input_df)
                    
                    # Calculate contribution
                    contributions = preprocessed_input * coefficients
                    
                    # Create contribution dataframe
                    contribution_df = pd.DataFrame({
                        'Feature': st.session_state.feature_names,
                        'Value': preprocessed_input[0],
                        'Coefficient': coefficients,
                        'Contribution': contributions[0]
                    })
                    
                    # Sort by absolute contribution
                    contribution_df = contribution_df.sort_values(by='Contribution', key=abs, ascending=False)
                    
                    # Display top 10 features
                    st.dataframe(contribution_df.head(10))
                    
                    # Plot contributions
                    fig4, ax4 = plt.subplots(figsize=(10, 6))
                    sns.barplot(
                        x='Contribution', 
                        y='Feature', 
                        data=contribution_df.head(10),
                        ax=ax4
                    )
                    ax4.set_title("Top Feature Contributions to Prediction")
                    st.pyplot(fig4)

# Instructions if no file uploaded
else:
    st.info("Please upload a CSV file to get started")
    
    # Example dataset format
    st.subheader("Expected Dataset Format")
    st.markdown("""
    Your dataset should include various health metrics. Here's an example of the Cleveland dataset format:
    """)
    
    example_data = {
        'age': [63, 37, 41, 56, 57],
        'sex': [1, 1, 0, 1, 0],  # 1 = male, 0 = female
        'cp': [3, 2, 1, 1, 0],  # chest pain type (categorical)
        'trestbps': [145, 130, 130, 120, 120],  # resting blood pressure
        'chol': [233, 250, 204, 236, 354],  # serum cholesterol
        'fbs': [1, 0, 0, 0, 0],  # fasting blood sugar > 120 mg/dl (categorical)
        'restecg': [0, 1, 0, 1, 1],  # resting electrocardiographic results (categorical)
        'thalach': [150, 187, 172, 178, 163],  # maximum heart rate achieved
        'exang': [0, 0, 0, 0, 1],  # exercise induced angina (categorical)
        'oldpeak': [2.3, 3.5, 1.4, 0.8, 0.6],  # ST depression induced by exercise
        'slope': [0, 2, 1, 2, 2],  # slope of the peak exercise ST segment (categorical)
        'ca': [0, 0, 0, 0, 0],  # number of major vessels colored by fluoroscopy
        'thal': [1, 2, 2, 2, 2],  # thalassemia (categorical)
        'target': [1, 0, 0, 0, 1]  # heart disease (0 = no, 1 = yes)
    }
    
    example_df = pd.DataFrame(example_data)
    st.dataframe(example_df)
    
    st.markdown("""
    **Note:** 
    - Your dataset should have a target column indicating heart disease status
    - Categorical features should be identified and encoded
    - Missing values will need to be handled
    - Features will be standardized before training
    """)
    
    # Download sample dataset
    st.markdown("### Download Sample Dataset")
    st.markdown("[Cleveland Heart Disease Dataset](https://archive.ics.uci.edu/static/public/45/heart+disease.zip)")

# Add some styling
st.markdown("""
<style>
    .stSlider>div>div>div>div {
        background: #4be1ff;
    }
    .st-b7 {
        color: #000000;
    }
    .st-c0 {
        background-color: #030303;
    }
    .st-bb {
        background-color: transparent;
    }
    .st-ae {
        background-color: transparent;
    }
    .st-af {
        color: #ffffff;
    }
    .st-ag {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)