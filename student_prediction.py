import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

def load_and_explore_data(file_path):
    """Load and perform initial exploration of the dataset"""
    print("="*50)
    print("STEP 1: DATA LOADING AND EXPLORATION")
    print("="*50)
    
    # Load the dataset
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Dataset columns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataset info:")
    print(df.info())
    print("\nBasic statistics:")
    print(df.describe())
    
    return df

def clean_data(df):
    """Clean the dataset"""
    print("\n" + "="*50)
    print("STEP 2: DATA CLEANING")
    print("="*50)
    
    print("Missing values before cleaning:")
    print(df.isnull().sum())
    
    # Handle missing values
    df_clean = df.dropna()  # Remove rows with missing values
    # Alternative: df_clean = df.fillna(df.mean()) for numerical columns
    
    # Remove duplicates
    print(f"\nDuplicate rows: {df_clean.duplicated().sum()}")
    df_clean = df_clean.drop_duplicates()
    
    print(f"Clean dataset shape: {df_clean.shape}")
    
    return df_clean

def visualize_data(df, target_col='exam_score'):
    """Create visualizations for data understanding"""
    print("\n" + "="*50)
    print("STEP 3: DATA VISUALIZATION")
    print("="*50)
    
    plt.figure(figsize=(15, 10))
    
    # Distribution of target variable
    plt.subplot(2, 3, 1)
    if target_col in df.columns:
        plt.hist(df[target_col], bins=20, edgecolor='black', alpha=0.7)
        plt.title(f'Distribution of {target_col}')
        plt.xlabel(target_col)
        plt.ylabel('Frequency')
    
    # Correlation heatmap
    plt.subplot(2, 3, 2)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   fmt='.2f', square=True)
        plt.title('Correlation Matrix')
    
    # Scatter plots for numeric features vs target
    numeric_features = [col for col in numeric_cols if col != target_col]
    
    for i, feature in enumerate(numeric_features[:4]):  # Show first 4 features
        plt.subplot(2, 3, i+3)
        if feature in df.columns and target_col in df.columns:
            plt.scatter(df[feature], df[target_col], alpha=0.6)
            plt.xlabel(feature)
            plt.ylabel(target_col)
            plt.title(f'{feature} vs {target_col}')
    
    plt.tight_layout()
    plt.show()
    
    # Print correlation with target
    if target_col in df.columns and len(numeric_cols) > 1:
        print(f"\nCorrelation with {target_col}:")
        correlations = correlation_matrix[target_col].sort_values(ascending=False)
        print(correlations)
    
    return correlation_matrix if len(numeric_cols) > 1 else None

def prepare_features(df, target_col='exam_score'):
    """Prepare features for modeling"""
    print("\n" + "="*50)
    print("STEP 4: FEATURE PREPARATION")
    print("="*50)
    
    # Identify target and features
    if target_col not in df.columns:
        print(f"Error: Target column '{target_col}' not found!")
        print(f"Available columns: {list(df.columns)}")
        return None, None
    
    features = [col for col in df.columns if col != target_col]
    
    # Handle categorical variables
    df_processed = df.copy()
    categorical_columns = df_processed.select_dtypes(include=['object']).columns
    
    le = LabelEncoder()
    for col in categorical_columns:
        if col != target_col:
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            print(f"Encoded categorical column: {col}")
    
    # Prepare X and y
    X = df_processed[features]
    y = df_processed[target_col]
    
    print(f"Features used: {features}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    return X, y

def train_model(X, y):
    """Train the linear regression model"""
    print("\n" + "="*50)
    print("STEP 5: MODEL TRAINING")
    print("="*50)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Train linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Print model coefficients
    print("\nModel Coefficients:")
    for feature, coef in zip(X.columns, model.coef_):
        print(f"{feature}: {coef:.4f}")
    print(f"Intercept: {model.intercept_:.4f}")
    
    return model, X_train, X_test, y_train, y_test

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Evaluate model performance"""
    print("\n" + "="*50)
    print("STEP 6: MODEL EVALUATION")
    print("="*50)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    print("Model Performance Metrics:")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Testing R²: {test_r2:.4f}")
    print(f"Testing MAE: {test_mae:.4f}")
    print(f"Testing RMSE: {np.sqrt(test_mse):.4f}")
    
    # Sample predictions
    print("\nSample Predictions vs Actual:")
    comparison = pd.DataFrame({
        'Actual': y_test[:10].values,
        'Predicted': y_test_pred[:10],
        'Difference': y_test[:10].values - y_test_pred[:10]
    })
    print(comparison)
    
    return y_test_pred, test_r2

def visualize_predictions(y_test, y_test_pred, model, feature_names):
    """Create prediction visualizations"""
    print("\n" + "="*50)
    print("STEP 7: PREDICTION VISUALIZATION")
    print("="*50)
    
    plt.figure(figsize=(15, 10))
    
    # Actual vs Predicted
    plt.subplot(2, 3, 1)
    plt.scatter(y_test, y_test_pred, alpha=0.7, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Scores')
    plt.ylabel('Predicted Scores')
    plt.title('Actual vs Predicted Scores')
    
    # Residuals plot
    plt.subplot(2, 3, 2)
    residuals = y_test - y_test_pred
    plt.scatter(y_test_pred, residuals, alpha=0.7, color='green')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Scores')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    
    # Feature importance
    plt.subplot(2, 3, 3)
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_
    })
    feature_importance = feature_importance.reindex(
        feature_importance.Coefficient.abs().sort_values(ascending=False).index
    )
    plt.barh(feature_importance['Feature'], feature_importance['Coefficient'])
    plt.xlabel('Coefficient Value')
    plt.title('Feature Importance')
    
    # Distribution of residuals
    plt.subplot(2, 3, 4)
    plt.hist(residuals, bins=20, alpha=0.7, color='orange', edgecolor='black')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Distribution of Residuals')
    
    plt.tight_layout()
    plt.show()

def bonus_tasks(X, y, X_train, X_test, y_train, y_test, base_r2):
    """Implement bonus tasks: polynomial regression and feature engineering"""
    print("\n" + "="*50)
    print("BONUS TASKS")
    print("="*50)
    
    # Polynomial Regression
    print("1. Polynomial Regression:")
    poly_model = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('linear', LinearRegression())
    ])
    
    poly_model.fit(X_train, y_train)
    y_test_poly_pred = poly_model.predict(X_test)
    poly_r2 = r2_score(y_test, y_test_poly_pred)
    
    print(f"   Linear Regression R²: {base_r2:.4f}")
    print(f"   Polynomial Regression R²: {poly_r2:.4f}")
    print(f"   Improvement: {poly_r2 - base_r2:.4f}")
    
    # Feature Engineering (if multiple features available)
    print("\n2. Feature Engineering:")
    if X.shape[1] > 1:
        X_engineered = X.copy()
        # Create interaction terms
        feature_pairs = []
        for i, col1 in enumerate(X.columns):
            for col2 in X.columns[i+1:]:
                interaction_col = f'{col1}_{col2}_interaction'
                X_engineered[interaction_col] = X[col1] * X[col2]
                feature_pairs.append(interaction_col)
        
        X_eng_train, X_eng_test, _, _ = train_test_split(
            X_engineered, y, test_size=0.2, random_state=42
        )
        
        eng_model = LinearRegression()
        eng_model.fit(X_eng_train, y_train)
        y_eng_pred = eng_model.predict(X_eng_test)
        eng_r2 = r2_score(y_test, y_eng_pred)
        
        print(f"   Base Model R²: {base_r2:.4f}")
        print(f"   Feature Engineered Model R²: {eng_r2:.4f}")
        print(f"   Improvement: {eng_r2 - base_r2:.4f}")
        print(f"   New features created: {len(feature_pairs)}")
    else:
        print("   Need multiple features for interaction terms")

def generate_report(df, model, test_r2, test_mse, test_mae, feature_names):
    """Generate final project report"""
    print("\n" + "="*60)
    print("STUDENT SCORE PREDICTION PROJECT REPORT")
    print("="*60)
    
    print(f"Dataset Size: {df.shape[0]} students")
    print(f"Number of Features: {len(feature_names)}")
    print(f"Features Used: {', '.join(feature_names)}")
    
    print(f"\nMODEL PERFORMANCE:")
    print(f"R² Score: {test_r2:.4f} ({test_r2*100:.1f}%)")
    print(f"RMSE: {np.sqrt(test_mse):.4f}")
    print(f"MAE: {test_mae:.4f}")
    
    # Interpretation
    if test_r2 >= 0.8:
        performance = "Excellent"
    elif test_r2 >= 0.6:
        performance = "Good"
    elif test_r2 >= 0.4:
        performance = "Fair"
    else:
        performance = "Poor"
    
    print(f"Model Performance: {performance}")
    
    print(f"\nTOP 3 MOST IMPORTANT FEATURES:")
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_
    }).reindex(pd.Series(model.coef_).abs().sort_values(ascending=False).index)
    
    for idx, row in feature_importance.head(3).iterrows():
        print(f"  {row['Feature']}: {row['Coefficient']:.4f}")
    
    print("="*60)

def main():
    """Main function to run the complete project"""
    print("STUDENT SCORE PREDICTION PROJECT")
    print("Task 1: Machine Learning Internship")
    
    # Get dataset file path
    file_path = "StudentPerformanceFactors.csv" 
    
    try:
        # Step 1: Load and explore data
        df = load_and_explore_data(file_path)
        
        # Step 2: Clean data
        df_clean = clean_data(df)
        
        # Step 3: Visualize data
        # Try common target column names
        possible_targets = ['exam_score', 'score', 'final_score', 'test_score', 'grade']
        target_col = None
        
        for col in possible_targets:
            if col in df_clean.columns:
                target_col = col
                break
        
        if target_col is None:
            print("Available columns:", list(df_clean.columns))
            target_col = input("Enter the name of the target column (exam scores): ")
        
        correlation_matrix = visualize_data(df_clean, target_col)
        
        # Step 4: Prepare features
        X, y = prepare_features(df_clean, target_col)
        
        if X is None or y is None:
            return
        
        # Step 5: Train model
        model, X_train, X_test, y_train, y_test = train_model(X, y)
        
        # Step 6: Evaluate model
        y_test_pred, test_r2 = evaluate_model(model, X_train, X_test, y_train, y_test)
        
        # Step 7: Visualize predictions
        visualize_predictions(y_test, y_test_pred, model, X.columns)
        
        # Calculate additional metrics for report
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Bonus tasks
        bonus_tasks(X, y, X_train, X_test, y_train, y_test, test_r2)
        
        # Generate final report
        generate_report(df_clean, model, test_r2, test_mse, test_mae, X.columns)
        
        print("\n✅ Project completed successfully!")
        print("📊 All visualizations have been displayed")
        print("📈 Model performance metrics calculated")
        print("🎯 Ready for submission!")
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found!")
        print("Please check the file path and try again.")
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Please check your dataset and try again.")

if __name__ == "__main__":
    main()