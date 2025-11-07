import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Read all data file
print("=== Data Exploration ===")

# 1. User basic information
try:
    user_id_df = pd.read_excel('user_id.xlsx')
    print(f"User ID data shape: {user_id_df.shape}")
    print(f"User ID columns: {list(user_id_df.columns)}")
    print(f"User ID dtypes:\n{user_id_df.dtypes}")
    print(f"Missing values: {user_id_df.isnull().sum().sum()}")
    print()
except Exception as e:
    print(f"Error reading user_id.xlsx: {e}")

# 2. User collection information
try:
    user_collect_df = pd.read_excel('user_collect.xlsx')
    print(f"User collect data shape: {user_collect_df.shape}")
    print(f"User collect columns: {list(user_collect_df.columns)}")
    print(f"Missing values: {user_collect_df.isnull().sum().sum()}")
    print()
except Exception as e:
    print(f"Error reading user_collect.xlsx: {e}")

# 3. User learning history
try:
    user_history_df = pd.read_excel('user_history.xlsx')
    print(f"User history data shape: {user_history_df.shape}")
    print(f"User history columns: {list(user_history_df.columns)}")
    print(f"Missing values: {user_history_df.isnull().sum().sum()}")
    print()
except Exception as e:
    print(f"Error reading user_history.xlsx: {e}")

# 4. User behavior logs
try:
    user_logs_df = pd.read_csv('user_logs.csv')
    print(f"User logs data shape: {user_logs_df.shape}")
    print(f"User logs columns: {list(user_logs_df.columns)}")
    print(f"Missing values: {user_logs_df.isnull().sum().sum()}")
    print()
except Exception as e:
    print(f"Error reading user_logs.csv: {e}")

# 5. User orders
try:
    user_orders_df = pd.read_excel('user_orders.xlsx')
    print(f"User orders data shape: {user_orders_df.shape}")
    print(f"User orders columns: {list(user_orders_df.columns)}")
    print(f"Missing values: {user_orders_df.isnull().sum().sum()}")
    print()
except Exception as e:
    print(f"Error reading user_orders.xlsx: {e}")

print("=== Data Exploration Complete ===")