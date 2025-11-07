import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class UserPaymentPredictionPipeline:
    def __init__(self):
        self.user_id_df = None
        self.user_collect_df = None
        self.user_history_df = None
        self.user_logs_df = None
        self.user_orders_df = None
        self.final_dataset = None
        
    def load_data(self):
        """Load all data sources"""
        print("=== Loading Data Sources ===")
        
        # 1. User basic information
        self.user_id_df = pd.read_excel('user_id.xlsx')
        print(f"Loaded user_id.xlsx: {self.user_id_df.shape}")
        
        # 2. User collection information
        self.user_collect_df = pd.read_excel('user_collect.xlsx')
        print(f"Loaded user_collect.xlsx: {self.user_collect_df.shape}")
        
        # 3. User learning history
        self.user_history_df = pd.read_excel('user_history.xlsx')
        print(f"Loaded user_history.xlsx: {self.user_history_df.shape}")
        
        # 4. User behavior logs
        self.user_logs_df = pd.read_csv('user_logs.csv', low_memory=False)
        print(f"Loaded user_logs.csv: {self.user_logs_df.shape}")
        
        # 5. User orders
        self.user_orders_df = pd.read_excel('user_orders.xlsx')
        print(f"Loaded user_orders.xlsx: {self.user_orders_df.shape}")
        
        print("=== Data Loading Complete ===")
        
    def clean_data(self):
        """Clean and preprocess data"""
        print("=== Data Cleaning ===")
        
        # Clean user_id data
        self.user_id_df = self._clean_user_id()
        
        # Clean user_collect data
        self.user_collect_df = self._clean_user_collect()
        
        # Clean user_history data
        self.user_history_df = self._clean_user_history()
        
        # Clean user_logs data
        self.user_logs_df = self._clean_user_logs()
        
        # Clean user_orders data
        self.user_orders_df = self._clean_user_orders()
        
        print("=== Data Cleaning Complete ===")
        
    def _clean_user_id(self):
        """Clean user_id data"""
        df = self.user_id_df.copy()
        
        # Convert create_time to datetime with error handling
        df['create_time'] = pd.to_datetime(df['create_time'], errors='coerce')
        
        # Fill missing values
        df['invitor_key'].fillna('none', inplace=True)
        df['phone'].fillna('', inplace=True)
        df['email'].fillna('', inplace=True)
        df['wechat_id'].fillna('', inplace=True)
        df['google_email'].fillna('', inplace=True)
        df['apple_id'].fillna('', inplace=True)
        df['is_mobile'].fillna(0, inplace=True)
        
        return df
        
    def _clean_user_collect(self):
        """Clean user_collect data"""
        df = self.user_collect_df.copy()
        
        # Convert datetime columns with error handling
        df['create_time'] = pd.to_datetime(df['create_time'], errors='coerce')
        df['update_time'] = pd.to_datetime(df['update_time'], errors='coerce')
        
        # Fill missing values
        df['value'].fillna('', inplace=True)
        df['has_send_benefit'].fillna(0, inplace=True)
        df['send_coin'].fillna(0, inplace=True)
        df['status'].fillna(0, inplace=True)
        
        return df
        
    def _clean_user_history(self):
        """Clean user_history data"""
        df = self.user_history_df.copy()
        
        # Convert datetime columns with error handling
        df['create_time'] = pd.to_datetime(df['create_time'], errors='coerce')
        df['update_time'] = pd.to_datetime(df['update_time'], errors='coerce')
        df['delete_time'] = pd.to_datetime(df['delete_time'], errors='coerce')
        
        # Fill missing values
        numeric_cols = ['score', 'duration', 'audio_duration', 'word_correct_num', 
                       'words_total', 'sentence_correct_num', 'sentence_practice_num', 
                       'sentence_total', 'practice_num', 'last_pos']
        for col in numeric_cols:
            df[col].fillna(0, inplace=True)
            
        df['word_type'].fillna('', inplace=True)
        df['ipractice_mode'].fillna('', inplace=True)
        df['is_mobile'].fillna(0, inplace=True)
        
        return df
        
    def _clean_user_logs(self):
        """Clean user_logs data"""
        df = self.user_logs_df.copy()
        
        # Convert datetime columns with error handling
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['create_time'] = pd.to_datetime(df['create_time'], errors='coerce')
        
        # Fill missing values
        df['device_type'].fillna('unknown', inplace=True)
        df['browser_type'].fillna('unknown', inplace=True)
        df['page_path'].fillna('', inplace=True)
        df['params'].fillna('', inplace=True)
        df['referrer'].fillna('', inplace=True)
        df['search_engine'].fillna('', inplace=True)
        df['track_value'].fillna('', inplace=True)
        
        return df
        
    def _clean_user_orders(self):
        """Clean user_orders data"""
        df = self.user_orders_df.copy()
        
        # Convert datetime columns with error handling
        df['create_time'] = pd.to_datetime(df['create_time'], errors='coerce')
        df['update_time'] = pd.to_datetime(df['update_time'], errors='coerce')
        
        # Fill missing values
        df['coupon_id'].fillna('', inplace=True)
        df['coin'].fillna(0, inplace=True)
        df['coupon_code'].fillna('', inplace=True)
        df['is_mobile'].fillna(0, inplace=True)
        
        return df
        
    def extract_features(self):
        """Extract all features"""
        print("=== Feature Extraction ===")
        
        # Get base user list
        users_df = self.user_id_df[['user_id', 'create_time', 'invitor_key', 'phone', 
                                   'email', 'wechat_id', 'google_email', 'apple_id', 
                                   'is_mobile']].copy()
        
        # Extract registration features
        reg_features = self._extract_registration_features(users_df)
        
        # Extract learning behavior features
        learn_features = self._extract_learning_features()
        
        # Extract access behavior features
        access_features = self._extract_access_features()
        
        # Extract payment target variable
        payment_features = self._extract_payment_features()
        
        # Merge all features
        self.final_dataset = reg_features.merge(learn_features, on='user_id', how='left')
        self.final_dataset = self.final_dataset.merge(access_features, on='user_id', how='left')
        self.final_dataset = self.final_dataset.merge(payment_features, on='user_id', how='left')
        
        # Fill missing values in final dataset
        self.final_dataset = self._fill_final_missing_values()
        
        print("=== Feature Extraction Complete ===")
        
    def _extract_registration_features(self, users_df):
        """Extract registration features"""
        print("Extracting registration features...")
        
        # Calculate registration days
        reference_date = datetime.now()
        users_df['registration_days'] = (reference_date - users_df['create_time']).dt.days
        
        # Extract contact methods
        users_df['has_phone'] = (users_df['phone'] != '').astype(int)
        users_df['has_email'] = (users_df['email'] != '').astype(int)
        users_df['has_wechat'] = (users_df['wechat_id'] != '').astype(int)
        users_df['has_google'] = (users_df['google_email'] != '').astype(int)
        users_df['has_apple'] = (users_df['apple_id'] != '').astype(int)
        
        # Count contact methods
        users_df['contact_methods_count'] = (users_df['has_phone'] + users_df['has_email'] + 
                                           users_df['has_wechat'] + users_df['has_google'] + 
                                           users_df['has_apple'])
        
        # Process invitor information
        users_df['has_invitor'] = (users_df['invitor_key'] != 'none').astype(int)
        
        # Process source channel (not present, set to unknown)
        users_df['source_channel'] = 'unknown'
        
        # Mobile user flag
        users_df['is_mobile_user'] = users_df['is_mobile'].astype(int)
        
        return users_df[['user_id', 'registration_days', 'source_channel', 'has_invitor',
                        'is_mobile_user', 'has_phone', 'has_email', 'contact_methods_count']]
    
    def _extract_learning_features(self):
        """Extract learning behavior features"""
        print("Extracting learning features...")
        
        df = self.user_history_df.copy()
        
        # Group by user_id
        learn_features = df.groupby('user_id').agg({
            'cid': 'nunique',  # Number of unique courses
            'score': ['mean', 'max', 'std', 'count'],
            'duration': 'sum',
            'word_correct_num': 'sum',
            'words_total': 'sum',
            'sentence_correct_num': 'sum',
            'sentence_total': 'sum',
            'practice_num': 'sum',
            'create_time': ['min', 'max']
        }).reset_index()
        
        # Flatten column names
        learn_features.columns = ['user_id', 'unique_courses', 'avg_score', 'max_score', 
                                'score_std', 'learning_sessions', 'total_duration',
                                'total_word_correct', 'total_words', 'total_sentence_correct',
                                'total_sentences', 'total_practices', 'first_learning_time',
                                'last_learning_time']
        
        # Calculate additional features
        learn_features['learning_days'] = (learn_features['last_learning_time'] - 
                                         learn_features['first_learning_time']).dt.days + 1
        learn_features['avg_sessions_per_day'] = (learn_features['learning_sessions'] / 
                                               learn_features['learning_days'].clip(lower=1))
        learn_features['avg_session_duration'] = (learn_features['total_duration'] / 
                                                   learn_features['learning_sessions'].clip(lower=1))
        
        # Calculate accuracy rates
        learn_features['word_accuracy'] = (learn_features['total_word_correct'] / 
                                           learn_features['total_words'].clip(lower=1))
        learn_features['sentence_accuracy'] = (learn_features['total_sentence_correct'] / 
                                               learn_features['total_sentences'].clip(lower=1))
        
        # Course completion rate (assuming each course has multiple sessions)
        learn_features['course_completion_rate'] = (learn_features['learning_sessions'] / 
                                                   learn_features['unique_courses'].clip(lower=1))
        
        # Fill missing values
        learn_features['score_std'].fillna(0, inplace=True)
        learn_features['word_accuracy'].fillna(0, inplace=True)
        learn_features['sentence_accuracy'].fillna(0, inplace=True)
        learn_features['course_completion_rate'].fillna(0, inplace=True)
        
        return learn_features[['user_id', 'learning_sessions', 'learning_days', 'avg_sessions_per_day',
                              'total_duration', 'avg_session_duration', 'avg_score', 'max_score',
                              'score_std', 'word_accuracy', 'sentence_accuracy', 'total_practices',
                              'course_completion_rate']]
    
    def _extract_access_features(self):
        """Extract access behavior features"""
        print("Extracting access features...")
        
        df = self.user_logs_df.copy()
        
        # Group by user_id
        access_features = df.groupby('user_id').agg({
            'uuid': 'count',  # Total visits
            'timestamp': ['min', 'max', 'nunique'],
            'page_path': 'nunique',
            'event_type': 'nunique',
            'device_type': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'unknown'
        }).reset_index()
        
        # Flatten column names
        access_features.columns = ['user_id', 'total_visits', 'first_visit', 'last_visit',
                                   'active_days', 'unique_pages', 'unique_events', 'primary_device']
        
        # Calculate additional features
        access_features['visit_frequency'] = (access_features['total_visits'] / 
                                           access_features['active_days'].clip(lower=1))
        access_features['pages_per_visit'] = (access_features['unique_pages'] / 
                                             access_features['total_visits'].clip(lower=1))
        
        # Multi-device usage
        device_counts = df.groupby('user_id')['device_type'].nunique().reset_index()
        device_counts.columns = ['user_id', 'device_count']
        access_features = access_features.merge(device_counts, on='user_id', how='left')
        access_features['is_multi_device'] = (access_features['device_count'] > 1).astype(int)
        
        return access_features[['user_id', 'total_visits', 'active_days', 'visit_frequency',
                               'unique_pages', 'unique_events', 'is_multi_device', 'primary_device']]
    
    def _extract_payment_features(self):
        """Extract payment/purchase features"""
        print("Extracting payment features...")
        
        df = self.user_orders_df.copy()
        
        # Create binary target variable
        payment_features = df.groupby('user_id').agg({
            'is_pay': 'max',  # Whether user has ever paid
            'price': 'sum',
            'create_time': 'count'
        }).reset_index()
        
        payment_features.columns = ['user_id', 'is_paid', 'total_spent', 'order_count']
        
        # Ensure all users are included (even those without orders)
        all_users = self.user_id_df[['user_id']].copy()
        payment_features = all_users.merge(payment_features, on='user_id', how='left')
        payment_features['is_paid'].fillna(0, inplace=True)
        payment_features['total_spent'].fillna(0, inplace=True)
        payment_features['order_count'].fillna(0, inplace=True)
        
        return payment_features
    
    def _fill_final_missing_values(self):
        """Fill missing values in final dataset"""
        df = self.final_dataset.copy()
        
        # Fill numeric columns with 0
        numeric_cols = ['learning_sessions', 'learning_days', 'avg_sessions_per_day',
                       'total_duration', 'avg_session_duration', 'avg_score', 'max_score',
                       'score_std', 'word_accuracy', 'sentence_accuracy', 'total_practices',
                       'course_completion_rate', 'total_visits', 'active_days',
                       'visit_frequency', 'unique_pages', 'unique_events', 'is_multi_device',
                       'total_spent', 'order_count', 'registration_days', 'source_channel_encoded',
                       'has_invitor', 'is_mobile_user', 'has_phone', 'has_email', 
                       'contact_methods_count', 'primary_device_encoded', 'immersive_ratio']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col].fillna(0, inplace=True)
        
        # Fill categorical columns
        if 'primary_device' in df.columns:
            df['primary_device'].fillna('unknown', inplace=True)
        if 'source_channel' in df.columns:
            df['source_channel'].fillna('unknown', inplace=True)
            
        return df
    
    def encode_categorical_variables(self):
        """Encode categorical variables"""
        print("=== Encoding Categorical Variables ===")
        
        df = self.final_dataset.copy()
        
        # Encode source_channel
        df['source_channel_encoded'] = pd.Categorical(df['source_channel']).codes
        
        # Encode primary_device
        df['primary_device_encoded'] = pd.Categorical(df['primary_device']).codes
        
        self.final_dataset = df
        print("=== Encoding Complete ===")
    
    def get_final_dataset(self):
        """Get the final dataset in required format"""
        required_columns = [
            'user_id', 'is_paid', 'registration_days', 'source_channel_encoded',
            'has_invitor', 'is_mobile_user', 'has_phone', 'has_email',
            'contact_methods_count', 'learning_sessions', 'learning_days',
            'avg_sessions_per_day', 'total_duration', 'avg_session_duration',
            'avg_score', 'max_score', 'score_std', 'word_accuracy',
            'sentence_accuracy', 'total_practices', 'course_completion_rate',
            'immersive_ratio', 'total_visits', 'active_days', 'visit_frequency',
            'unique_pages', 'unique_events', 'is_multi_device', 'primary_device_encoded'
        ]
        
        # Add immersive_ratio (placeholder for now)
        if 'immersive_ratio' not in self.final_dataset.columns:
            self.final_dataset['immersive_ratio'] = 0.5  # Default value
        
        # Select only required columns
        final_df = self.final_dataset[required_columns].copy()
        
        return final_df
    
    def save_dataset(self, filename='final_training_dataset.csv'):
        """Save the final dataset"""
        final_df = self.get_final_dataset()
        final_df.to_csv(filename, index=False)
        print(f"Final dataset saved to {filename}")
        print(f"Dataset shape: {final_df.shape}")
        print(f"Missing values: {final_df.isnull().sum().sum()}")

def main():
    """Main execution function"""
    pipeline = UserPaymentPredictionPipeline()
    
    # Load data
    pipeline.load_data()
    
    # Clean data
    pipeline.clean_data()
    
    # Extract features
    pipeline.extract_features()
    
    # Encode categorical variables
    pipeline.encode_categorical_variables()
    
    # Save final dataset
    pipeline.save_dataset()
    
    # Display summary
    final_df = pipeline.get_final_dataset()
    print("\n=== Final Dataset Summary ===")
    print(f"Shape: {final_df.shape}")
    print(f"Paid users: {final_df['is_paid'].sum()}")
    print(f"Payment rate: {final_df['is_paid'].mean():.3f}")
    print("\nFirst few rows:")
    print(final_df.head())

if __name__ == "__main__":
    main()
