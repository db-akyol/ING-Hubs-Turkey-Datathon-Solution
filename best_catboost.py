from scipy.stats import rankdata
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, QuantileTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.feature_selection import mutual_info_classif
from lightgbm import early_stopping, log_evaluation
import gc
import warnings
warnings.filterwarnings('ignore')

# ===== VERİ YÜKLEME =====
print("Veri dosyaları yükleniyor...")
customer_history = pd.read_csv("customer_history.csv")
customers = pd.read_csv("customers.csv")
reference_data = pd.read_csv("referance_data.csv")
reference_data_test = pd.read_csv("referance_data_test.csv")
sample_submission = pd.read_csv("sample_submission.csv")

# Tarih kolonlarını datetime formatına çevir
customer_history["date"] = pd.to_datetime(
    customer_history["date"], errors="coerce")
reference_data["ref_date"] = pd.to_datetime(
    reference_data["ref_date"], errors="coerce")
reference_data_test["ref_date"] = pd.to_datetime(
    reference_data_test["ref_date"], errors="coerce")

print(f"customer_history: {customer_history.shape}")
print(f"customers: {customers.shape}")
print(f"reference_data: {reference_data.shape}")

# ===== VERİ BİRLEŞTİRME =====
print("\n Veriler birleştiriliyor...")
train_df = reference_data.merge(customers, on='cust_id', how='left')
test_df = reference_data_test.merge(customers, on='cust_id', how='left')

print(f"train_df shape: {train_df.shape}")
print(f"test_df shape: {test_df.shape}")

# ===== FEATURE ENGINEERING =====
print("\n Özellikler oluşturuluyor...")

# 1. Tüm istatistikler (mean, std, min, max, median)
agg_all = (
    customer_history.groupby("cust_id")
    .agg({
        "mobile_eft_all_cnt": ["mean", "std", "min", "max", "median"],
        "mobile_eft_all_amt": ["mean", "std", "min", "max", "median"],
        "cc_transaction_all_cnt": ["mean", "std", "min", "max", "median"],
        "cc_transaction_all_amt": ["mean", "std", "min", "max", "median"],
        "active_product_category_nbr": ["mean", "std", "min", "max", "median"]
    })
    .reset_index()
)
agg_all.columns = ["cust_id"] + [f"{col[0]}_{col[1]}" if col[1] != '<lambda_0>' and col[1] !=
                                 '<lambda_1>' else f"{col[0]}_q25" if col[1] == '<lambda_0>' else f"{col[0]}_q75" for col in agg_all.columns[1:]]
agg_all = agg_all.fillna(0)

# 2. Zaman bazlı özellikler: Son 1, 3, 6 ay
for months in [1, 3, 6]:
    temp = (
        customer_history.sort_values("date")
        .groupby("cust_id")
        .tail(months)
        .groupby("cust_id")
        .agg({
            "mobile_eft_all_cnt": "mean",
            "mobile_eft_all_amt": "mean",
            "cc_transaction_all_cnt": "mean",
            "cc_transaction_all_amt": "mean",
            "active_product_category_nbr": "mean"
        })
        .reset_index()
    )
    temp.columns = ["cust_id"] + \
        [f"last{months}m_{col}" for col in temp.columns[1:]]
    agg_all = agg_all.merge(temp, on="cust_id", how="left")

# 3. İlk ve son ay karşılaştırması
first_month = (
    customer_history.sort_values("date")
    .groupby("cust_id")
    .head(1)
    .loc[:, ["cust_id", "mobile_eft_all_cnt", "mobile_eft_all_amt",
             "cc_transaction_all_cnt", "cc_transaction_all_amt"]]
)
first_month.columns = ["cust_id"] + \
    [f"first_{col}" for col in first_month.columns[1:]]

last_month = (
    customer_history.sort_values("date")
    .groupby("cust_id")
    .tail(1)
    .loc[:, ["cust_id", "mobile_eft_all_cnt", "mobile_eft_all_amt",
             "cc_transaction_all_cnt", "cc_transaction_all_amt"]]
)
last_month.columns = ["cust_id"] + \
    [f"last_{col}" for col in last_month.columns[1:]]

agg_all = agg_all.merge(first_month, on="cust_id", how="left")
agg_all = agg_all.merge(last_month, on="cust_id", how="left")

# 4. Müşteri davranış sayısı (kaç ay data var)
behavior_count = customer_history.groupby(
    "cust_id").size().reset_index(name="behavior_months")
agg_all = agg_all.merge(behavior_count, on="cust_id", how="left")

# 5. Momentum özellikleri (son 3 ay - önceki 3 ay)
last_3 = customer_history.sort_values("date").groupby(
    "cust_id").tail(3).groupby("cust_id").mean()
prev_3 = customer_history.sort_values("date").groupby("cust_id").apply(
    lambda x: x.iloc[-6:-3] if len(x) >= 6 else x.iloc[:0]).reset_index(drop=True)
if len(prev_3) > 0:
    prev_3_agg = prev_3.groupby("cust_id").mean()
    momentum = (last_3 - prev_3_agg).add_suffix("_momentum").reset_index()
    agg_all = agg_all.merge(momentum[["cust_id", "mobile_eft_all_cnt_momentum", "cc_transaction_all_cnt_momentum"]],
                            on="cust_id", how="left")


# Sonsuz ve NaN değerleri temizliyoruz
agg_all = agg_all.replace([np.inf, -np.inf], 0).fillna(0)

# train ve test df'i agg_all ile birleştir
train_df = train_df.merge(agg_all, on="cust_id", how="left")
test_df = test_df.merge(agg_all, on="cust_id", how="left")

# 10. Demografik etkileşimler
train_df["age_tenure"] = train_df["age"] * train_df["tenure"]
test_df["age_tenure"] = test_df["age"] * test_df["tenure"]

train_df["age_squared"] = train_df["age"] ** 2
test_df["age_squared"] = test_df["age"] ** 2

train_df["tenure_squared"] = train_df["tenure"] ** 2
test_df["tenure_squared"] = test_df["tenure"] ** 2

print(f"train_df shape after merge: {train_df.shape}")
print(f"test_df shape after merge: {test_df.shape}")

# ===== VERİ TEMİZLİĞİ =====
print("\n Veri temizliği yapılıyor...")

# Feature ve target ayrımı
y = train_df["churn"]
X = train_df.drop(["churn", "cust_id", "ref_date"], axis=1, errors="ignore")
X_test = test_df.drop(["cust_id", "ref_date"], axis=1, errors="ignore")

# Kategorik kolonları belirt (CatBoost bunları kendisi encode edecek)
cat_cols = ["gender", "province", "religion", "work_type", "work_sector"]
for col in cat_cols:
    X[col] = X[col].astype(str)
    X_test[col] = X_test[col].astype(str)

# Sayısal kolonlarda eksik değerleri median ile doldur
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    median_val = X[col].median()
    X[col] = X[col].fillna(median_val)
    X_test[col] = X_test[col].fillna(median_val)


print(f"Train shape: {X.shape}, Test shape: {X_test.shape}")


# ===== YARDIMCI FONKSİYONLAR =====


def gini(y_true, y_pred):
    auc = roc_auc_score(y_true, y_pred)
    return 2 * auc - 1


def recall_at_10pct(y_true, y_pred):
    cutoff = np.percentile(y_pred, 90)
    return y_true[y_pred >= cutoff].sum() / y_true.sum()


def lift_at_10pct(y_true, y_pred):
    cutoff = np.percentile(y_pred, 90)
    top = y_pred >= cutoff
    return (y_true[top].sum() / top.sum()) / y_true.mean()


def competition_metric(y_true, y_pred, verbose=True):
    g_b, r_b, l_b = 0.38515, 0.18469, 1.84715
    g = gini(y_true, y_pred)
    r = recall_at_10pct(y_true, y_pred)
    l = lift_at_10pct(y_true, y_pred)
    score = 0.4*(g/g_b) + 0.3*(r/r_b) + 0.3*(l/l_b)
    if verbose:
        print(
            f"Gini: {g:.5f}, Recall@10: {r:.5f}, Lift@10: {l:.5f}, CompScore: {score:.5f}")
    return score


# # ===== SAMPLE WEIGHTS (Daha agresif) =====
# print("\n⚖️ Sample weights hesaplanıyor...")
# # Churn sınıfına 3x daha fazla ağırlık
# sample_weights = np.ones(len(y))
# sample_weights[y == 1] = 3.0
# Bu işlemi cat_params içinde 'auto_class_weights': 'Balanced' ile yapıyoruz.


# ===== STRATIFIED K-FOLD =====
skf = StratifiedKFold(n_splits=7, shuffle=True, random_state=42)


# ===== CATBOOST =====
print("\n CatBoost modeli eğitiliyor...")

cat_params = {
    'loss_function': 'Logloss',
    'eval_metric': 'AUC',
    'learning_rate': 0.008,
    'depth': 6,
    'iterations': 4000,
    'random_seed': 42,
    'early_stopping_rounds': 150,
    'use_best_model': True,
    'verbose': 0,
    'l2_leaf_reg': 3,
    'bagging_temperature': 0.4,
    'random_strength': 0.4,
    'border_count': 254,
    'auto_class_weights': 'Balanced',  # Sample weights burada yapılıyor.
    'task_type': 'GPU',
    'devices': '0',
}


cat_oof = np.zeros(len(X))
cat_test = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"CatBoost Fold {fold+1}/{skf.n_splits}")
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    train_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, cat_features=cat_cols)
    test_pool = Pool(X_test, cat_features=cat_cols)

    model = CatBoostClassifier(**cat_params)
    model.fit(train_pool, eval_set=val_pool, verbose=0)

    cat_oof[val_idx] = model.predict_proba(X_val)[:, 1]
    cat_test += model.predict_proba(X_test)[:, 1] / skf.n_splits

    del model, train_pool, val_pool
    gc.collect()

print("CatBoost tamamlandı.")
print("CatBoost:")
cat_score = competition_metric(y, cat_oof)


submission_catboost = pd.DataFrame({
    "cust_id": reference_data_test['cust_id'],
    "churn": cat_test  # CatBoost'un test tahminleri
})

submission_catboost.to_csv("submission_catboost_only.csv", index=False)
print("submission_catboost_only.csv kaydedildi!")

# Submission results
print("\n Submission sonuçları")
print("Public score : 1.20299")
print("Private score:  1.25274")
