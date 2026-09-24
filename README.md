# ING Hubs Türkiye Datathon — Müşteri Churn Tahmini Çözümü

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="CatBoost" src="https://img.shields.io/badge/CatBoost-GPU-FFCC00?logo=catboost&logoColor=black">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-StratifiedKFold-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-Feature%20Engineering-150458?logo=pandas&logoColor=white">
  <img alt="Private Score" src="https://img.shields.io/badge/Private%20Score-1.25274-success">
  <img alt="Public Score" src="https://img.shields.io/badge/Public%20Score-1.20299-blue">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

ING Hubs Türkiye Datathon'u, bir bankanın müşteri tabanında **kimin bankadan ayrılacağını (churn)** önceden tahmin etmeyi hedefleyen bir tablo verisi (tabular) yarışmasıdır. Elimizde 176 bin müşteriye ait demografik bilgiler ve 5,3 milyon satırlık aylık işlem geçmişi bulunuyor; amaç referans tarihi itibarıyla her müşteri için bir churn olasılığı üretmek. Bu depo, yarışmanın **tek model (single-model) CatBoost** çözümünü içeriyor: aylık davranış geçmişinden türetilen 61 özellik, 7 katlı stratified cross-validation ve dengesiz sınıf için `Balanced` ağırlıklandırma. Nihai submission **Public 1.20299 / Private 1.25274** skorlarına ulaştı — yani model public'ten private'a **bozulmadı, aksine yükseldi**; bu da kurulan validasyon şemasının sağlamlığının en net göstergesi.

---

## Problem Tanımı

Her müşteri için, referans tarihinden sonra bankadan ayrılma (`churn = 1`) olasılığını tahmin etmek.

Problemin zorlukları:

| Zorluk | Detay |
|---|---|
| **Sınıf dengesizliği** | Eğitim setinde churn oranı yalnızca **%14.16** (18.870 / 133.287) |
| **Çok seviyeli veri** | Müşteri başına tek satır değil; 5.359.609 satırlık **aylık zaman serisi** geçmişi var |
| **Zayıf lineer sinyal** | Hiçbir tek özelliğin hedefle korelasyonu **0.035'i geçmiyor** — sinyal etkileşimlerde ve zamansal desenlerde saklı |
| **Yüksek kardinaliteli kategorikler** | `province`, `work_sector` gibi kolonlar naif one-hot ile patlıyor |

### Yarışma Metriği

Yarışma, tek bir metrik yerine **üç iş metriğinin ağırlıklı ve normalize edilmiş bileşimini** kullanıyor. Bu metrik `best_catboost.py` içinde birebir yeniden üretildi ve CV boyunca optimize edilen hedef oldu:

```python
score = 0.4 * (Gini / 0.38515) + 0.3 * (Recall@10% / 0.18469) + 0.3 * (Lift@10% / 1.84715)
```

- **Gini** = `2 × AUC − 1` → genel sıralama kalitesi
- **Recall@10%** → en riskli %10'luk dilimde gerçek churn'lerin ne kadarını yakaladık
- **Lift@10%** → bu dilimin rastgele seçime göre kaç kat daha isabetli olduğu

Metriğin %60'ı **top-%10 dilimine** bakıyor. Bu, problemin gerçek hayattaki karşılığıdır: bir elde tutma (retention) kampanyasının bütçesi sınırlıdır, herkesi değil **en riskli %10'u** doğru seçmek gerekir. Modelleme kararları bu gerçeğe göre alındı.

---

## Veri Seti ve Keşifsel Veri Analizi (EDA)

| Dosya | Boyut | İçerik |
|---|---|---|
| `customer_history.csv` | **(5.359.609, 7)** | Müşteri × ay bazında mobil EFT ve kredi kartı işlem adet/tutarları, aktif ürün kategorisi sayısı |
| `customers.csv` | **(176.293, 8)** | `age`, `tenure`, `gender`, `province`, `religion`, `work_type`, `work_sector` |
| `referance_data.csv` | **(133.287, 3)** | Eğitim: `cust_id`, `ref_date`, `churn` |
| `referance_data_test.csv` | **(43.006, 2)** | Test: `cust_id`, `ref_date` |

### 1. Hedef Değişken Dengesizliği

Churn eden müşteriler tüm tabanın yalnızca **%14.2**'si. Bu, hem `auto_class_weights='Balanced'` kullanımını hem de tüm CV katmanlarında **stratified** bölme zorunluluğunu doğuruyor.

![Churn dağılımı: 114.417 kalan müşteriye karşılık 18.870 ayrılan müşteri (%14.2)](01_churn_distribution.png)

Yaş–tenure düzleminde churn eden ve etmeyen müşteriler neredeyse tamamen iç içe geçmiş durumda — tek başına demografi ile ayrım yapmak mümkün değil:

![Churn dağılımı ve yaş–tenure kırılımında churn sınıflarının dağılımı](01_.png)

### 2. Demografik Analiz

Demografik kırılımların hepsinde churn oranı **%13–16 bandında sıkışmış** durumda: cinsiyetler arasında pratikte fark yok, çalışma tiplerinde en yüksek (Retired ~%16.5) ile en düşük (Student ~%13) arasındaki fark birkaç puan, sektör ve il bazında da tablo benzer. **Çıkarım:** demografi tek başına ayırt edici değil, sinyalin davranışsal veriden gelmesi gerekiyor.

![Yaş, tenure, cinsiyet, çalışma tipi, sektör ve il bazında churn kırılımları](02_demographic_analysis.png)

### 3. Davranışsal Analiz

Mobil EFT ve kredi kartı işlem dağılımları **son derece sağa çarpık**; müşterilerin büyük bölümü sıfıra yakın işlem yapıyor, uzun bir kuyruk çok yüksek hacimlere uzanıyor. Aktif ürün kategorisi sayısı ise ayrık bir değişken (çoğunlukla 2 veya 3) ve churn sınıfları arasında görünür bir oransal fark yaratıyor — nitekim bu değişken ileride modelin **en önemli özelliği** olacak.

![Mobil EFT adet/tutar, kredi kartı işlem adedi ve aktif ürün kategorisi sayısının churn sınıflarına göre dağılımı](03_behavioral_analysis.png)

### 4. Zaman Serisi Trendi

Veri **2016-01 ile 2019-06** arasını kapsıyor. Hem mobil EFT hem kredi kartı toplam işlem hacmi 2017 ortasından itibaren keskin ve istikrarlı biçimde düşüyor. Bunun nedeni müşterilerin zaman içinde tabandan ayrılması — yani **portföyün eriyişi verinin kendisinde görünür durumda**. Bu gözlem, "son N ay" ve "momentum" özelliklerinin neden kritik olduğunu doğrudan açıklıyor: mutlak seviyeden çok **yakın dönemdeki değişim yönü** churn'ü taşıyor.

![Aylık toplam mobil EFT ve kredi kartı işlem hacminin 2016–2019 trendi](04_time_series_analysis.png)

### 5. Korelasyon Analizi — Sinyal Neden Lineer Değil?

Hedefle en güçlü korelasyona sahip özellik bile yalnızca **+0.032** (`active_product_category_nbr_std`). En güçlü negatif korelasyon ise **−0.021** (`last3m_cc_transaction_all_amt`). Yani bu problemde **lineer model şansı yok**; değer, gradient boosting'in yakaladığı **non-lineer etkileşimlerden** geliyor.

![Hedef değişkenle en yüksek pozitif ve negatif korelasyona sahip özellikler](02_feature_correlation.png)

Genişletilmiş korelasyon görünümü (Top/Bottom 15) aynı tabloyu doğruluyor — tüm korelasyonlar ±0.035 bandının içinde:

![Feature engineering sonrası Top 15 pozitif ve Bottom 15 negatif korelasyonlar](05_feature_importance_correlation.png)

En yüksek korelasyonlu özelliklerin sınıf bazlı dağılımları ve özet istatistikler (61 özellik: 5 kategorik + 56 sayısal):

![En önemli özelliklerin churn sınıflarına göre dağılımı ve veri seti özet istatistikleri](06_top_features_distribution.png)

---

## Feature Engineering

5,3 milyon satırlık aylık geçmişi müşteri başına tek satıra indirgerken amaç **zamansal bilgiyi kaybetmemekti**. Beş aşamalı bir şema kuruldu; sonuçta 8 ham kolondan **61 özellik** üretildi.

### 1. Tam Geçmiş İstatistikleri (25 özellik)

5 davranışsal kolonun (`mobile_eft_all_cnt/amt`, `cc_transaction_all_cnt/amt`, `active_product_category_nbr`) her biri için `mean`, `std`, `min`, `max`, `median`. `std` özellikle değerli: müşterinin davranış **istikrarsızlığını** ölçüyor.

### 2. Kayan Zaman Pencereleri — Son 1 / 3 / 6 Ay (15 özellik)

```python
for months in [1, 3, 6]:
    customer_history.sort_values("date").groupby("cust_id").tail(months) \
        .groupby("cust_id").agg({...: "mean"})
```

Aynı 5 kolonun **son 1, 3 ve 6 aylık ortalamaları**. Bu üçlü pencere modele bir "yakınlık merdiveni" veriyor: çok yakın geçmiş (1 ay), kısa vade (3 ay) ve orta vade (6 ay) arasındaki farkı model kendisi öğrenebiliyor.

### 3. İlk Ay vs. Son Ay (8 özellik)

Müşterinin **ilk gözlemlenen ayı** (`head(1)`) ve **son ayı** (`tail(1)`) ayrı özellikler olarak eklendi. Böylece model, müşterinin başlangıç seviyesi ile bitiş seviyesi arasındaki farkı içselleştirebiliyor — uzun vadeli aşınmanın doğrudan sinyali.

### 4. Momentum — Trendin Türevi (2 özellik)

```python
last_3 = history.groupby("cust_id").tail(3).groupby("cust_id").mean()
prev_3 = history.groupby("cust_id").apply(lambda x: x.iloc[-6:-3] if len(x) >= 6 else x.iloc[:0])
momentum = last_3 - prev_3.groupby("cust_id").mean()
```

**Son 3 ay eksi önceki 3 ay.** Bu, çözümün en ayırt edici fikirlerinden biri: mutlak işlem seviyesi değil, **davranışın ivmesi** ölçülüyor. Ayrılmaya hazırlanan müşteri önce yavaşlar; momentum bunu seviyeden çok daha erken yakalar. EDA'daki düşen trend grafiği tam olarak bu özelliği motive etti.

### 5. Aktivite Süresi ve Demografik Etkileşimler (4 özellik)

- `behavior_months` — müşterinin kaç aylık geçmişi olduğu (ilişkinin ömrü)
- `age_tenure` = `age × tenure` — genç/yeni ile yaşlı/köklü müşteriyi ayıran etkileşim
- `age_squared`, `tenure_squared` — yaş ve müşterilik süresinin **non-lineer** etkisini yakalamak için

### Veri Temizliği

- `inf` / `-inf` → `0`, kalan `NaN` → `0` (agregasyon kaynaklı)
- Sayısal kolonlarda eksik değerler **train medyanı** ile dolduruldu ve **aynı medyan test'e uygulandı** → data leakage önlendi
- Kategorik kolonlar (`gender`, `province`, `religion`, `work_type`, `work_sector`) `str`'e çevrildi ve **manuel encode edilmedi**

**Sonuç:** `train: (133.287, 61)` · `test: (43.006, 61)` — 5 kategorik, 56 sayısal.

---

## Model

### Neden CatBoost?

Kategorik kolonlarda `province` gibi yüksek kardinaliteli alanlar var. CatBoost'un **ordered target statistics** yaklaşımı, klasik target encoding'in yol açtığı sızıntı olmadan bu kolonları doğrudan işleyebiliyor. Bu nedenle `LabelEncoder`/one-hot tamamen atlandı ve kategorikler `cat_features` olarak modele teslim edildi.

### Hiperparametreler

```python
cat_params = {
    'loss_function':         'Logloss',
    'eval_metric':           'AUC',
    'learning_rate':         0.008,      # çok düşük LR + çok iterasyon
    'depth':                 6,
    'iterations':            4000,
    'early_stopping_rounds': 150,
    'use_best_model':        True,
    'l2_leaf_reg':           3,
    'bagging_temperature':   0.4,
    'random_strength':       0.4,
    'border_count':          254,        # sürekli değişkenler için ince quantization
    'auto_class_weights':    'Balanced', # %14 churn dengesizliğine karşı
    'random_seed':           42,
    'task_type':             'GPU',
    'devices':               '0',
}
```

Tasarım gerekçeleri:

- **`learning_rate=0.008` + `iterations=4000`** — agresif değil, sabırlı öğrenme. Düşük LR ile çok sayıda ağaç, erken durdurma ile birlikte en dayanıklı kombinasyon.
- **`depth=6`** — 61 özellik ve 133K satır için aşırı derin ağaçlar ezberlemeye gidiyor; 6 seviyesi etkileşim kapasitesi ile genelleme arasındaki denge noktası.
- **`auto_class_weights='Balanced'`** — manuel `sample_weight = 3.0` denemesi yerine tercih edildi. Kodda bu alternatif bilinçli olarak yorum satırına alınıp gerekçesi yazılmış durumda.
- **`border_count=254`** — işlem tutarları gibi geniş aralıklı sürekli değişkenlerde bölme noktası çözünürlüğünü maksimize eder.
- **`bagging_temperature` + `random_strength`** — Bayesian bootstrap ve bölme skorlarına eklenen gürültü ile çift katmanlı regularizasyon.

### Validasyon Stratejisi

```python
skf = StratifiedKFold(n_splits=7, shuffle=True, random_state=42)
```

- **7 katlı Stratified K-Fold** — %14'lük churn oranı her katta korunuyor. 5 yerine 7 kat, OOF tahmininin varyansını düşürüyor.
- Her kat kendi **validation set'i üzerinde erken durduruluyor** (`use_best_model=True`), böylece her fold kendi optimal ağaç sayısını buluyor.
- **Out-of-fold (OOF)** tahminleri ile tüm eğitim seti üzerinde sızıntısız skor hesaplanıyor.
- Test tahminleri **7 katın ortalaması** olarak üretiliyor (`cat_test += predict_proba / n_splits`) — bagging etkisiyle tek modelden daha kararlı.
- Her fold sonunda `del model` + `gc.collect()` ile bellek temizliği.

### Model Ne Öğrendi?

En önemli özelliklerin tamamı **mühendislikle üretilmiş** özellikler — ham kolonların hiçbiri ilk sıralarda değil. Aktif ürün kategorisi sayısının istatistikleri (`mean`, `min`, `std`) zirveyi domine ediyor; hemen ardından **son 6 ay / son 1 ay pencereleri**, `behavior_months` ve **momentum** özellikleri geliyor. Bu, feature engineering şemasının doğrudan doğrulanmasıdır: bir müşterinin **kaç üründe aktif olduğu ve bunun zaman içinde nasıl değiştiği**, churn'ün en güçlü habercisi.

![CatBoost feature importance — Top 20 ve Top 30 en önemli özellikler](07_catboost_feature_importance.png)

---

## Sonuçlar

### Out-of-Fold (7-Fold CV) Performansı

Notebook çıktısından birebir alınan değerler:

```
Gini: 0.44384   Recall@10: 0.22289   Lift@10: 2.22888   CompScore: 1.18501
```

| Metrik | OOF Değeri | Yarışma Baseline'ı | Baseline'a Oran |
|---|---|---|---|
| **Gini** | **0.44384** | 0.38515 | **1.152×** |
| **Recall@10%** | **0.22289** | 0.18469 | **1.207×** |
| **Lift@10%** | **2.22888** | 1.84715 | **1.207×** |
| **ROC-AUC** | **0.7219** | — | — |
| **Competition Score** | **1.18501** | 1.00 | **1.185×** |

**Lift@10% = 2.23**, modelin en riskli %10'luk dilimde rastgele seçime göre **2,2 kat daha fazla gerçek churn** yakaladığı anlamına gelir. İş tarafında bu, aynı retention bütçesiyle iki kattan fazla etki demektir.

![ROC eğrisi (AUC=0.7219), Precision-Recall eğrisi, tahmin skorlarının dağılımı ve confusion matrix](08_model_performance.png)

Performans grafikleri modelin karakterini açıkça gösteriyor: `Balanced` ağırlıklandırma nedeniyle 0.5 eşiğinde model **agresif biçimde churn tahmin ediyor** (18.870 gerçek churn'ün 13.928'ini yakalıyor, buna karşılık yüksek sayıda false positive üretiyor). Bu **bilinçli bir tercih**: yarışma metriği sabit eşikteki isabete değil, **olasılık sıralamasının kalitesine** (Gini) ve **üst dilimdeki yakalama oranına** (Recall@10, Lift@10) bakıyor.

### Leaderboard Skorları

| | Skor |
|---|---|
| **Public** | **1.20299** |
| **Private** | **1.25274** |

Private skorun public'in de OOF'un da **üzerine çıkması** çözümün en güçlü yanıdır: model leaderboard'a overfit olmadı, 7 katlı stratified CV gerçek genelleme performansının **muhafazakâr (alt sınır) bir tahmini** olarak çalıştı.

### Test Seti Tahmin Dağılımı

Test tahminleri **0.0–0.8 aralığına yayılmış**, ortalama 0.4157 ve medyan 0.4493 ile iki tepeli (bimodal) bir dağılım oluşturuyor. Skorlar 0 ve 1'e yığılmıyor — model **kararlı ama aşırı özgüvenli değil**, yani olasılıklar iş tarafında sıralama ve segmentasyon için doğrudan kullanılabilir durumda. Percentile analizi 0.5 eşiğinin yaklaşık 57. persentile denk geldiğini gösteriyor.

![Test seti churn tahmin dağılımı ve churn skorunun percentile analizi](09_test_predictions_distribution.png)

---

## Kurulum ve Çalıştırma

### Gereksinimler

```bash
pip install pandas numpy scipy scikit-learn catboost lightgbm xgboost matplotlib seaborn
```

> **Not:** `best_catboost.py` varsayılan olarak `task_type='GPU'` ile çalışır. GPU yoksa bu satırı ve `'devices': '0'` satırını kaldırın veya `'task_type': 'CPU'` yapın. Notebook (`only_catboost.ipynb`) zaten CPU ayarıyla gelir.

### Veri Dosyaları

Yarışma veri dosyaları depoda yer almaz. Aşağıdaki dosyaları proje kök dizinine yerleştirin:

```
customer_history.csv
customers.csv
referance_data.csv
referance_data_test.csv
sample_submission.csv
```

### Çalıştırma

```bash
# Depoyu klonlayın
git clone https://github.com/db-akyol/ING-Hubs-Turkey-Datathon-Solution.git
cd ING-Hubs-Turkey-Datathon-Solution

# Uçtan uca pipeline (veri yükleme → feature engineering → 7-fold CV → submission)
python best_catboost.py
```

Çıktı: `submission_catboost_only.csv` (`cust_id`, `churn` kolonları).

Adım adım incelemek için `only_catboost.ipynb` notebook'unu açabilirsiniz — tüm hücre çıktıları (veri boyutları, CV logları, nihai metrikler) kayıtlı haldedir.

---

## Dosya Yapısı

```
ING-Hubs-Turkey-Datathon-Solution/
├── best_catboost.py                      # Uçtan uca pipeline (GPU) — nihai çözüm
├── only_catboost.ipynb                   # Adım adım notebook, çıktılarıyla birlikte
│
├── 01_churn_distribution.png             # Hedef değişken dengesizliği
├── 01_.png                               # Churn dağılımı + yaş/tenure scatter
├── 02_demographic_analysis.png           # Demografik kırılımlar (6 panel)
├── 02_feature_correlation.png            # Hedefle Top 10 pozitif/negatif korelasyon
├── 03_behavioral_analysis.png            # İşlem davranışı dağılımları
├── 04_time_series_analysis.png           # 2016–2019 aylık işlem trendi
├── 05_feature_importance_correlation.png # Genişletilmiş korelasyon (Top/Bottom 15)
├── 06_top_features_distribution.png      # En önemli özelliklerin sınıf dağılımları
├── 07_catboost_feature_importance.png    # CatBoost feature importance (Top 20/30)
├── 08_model_performance.png              # ROC, PR, skor dağılımı, confusion matrix
├── 09_test_predictions_distribution.png  # Test tahmin dağılımı + percentile analizi
│
├── LICENSE                               # MIT
└── .gitignore
```

---

## Öne Çıkan Teknik Kararlar

| Karar | Gerekçe |
|---|---|
| **Momentum özellikleri** (son 3 ay − önceki 3 ay) | Mutlak seviye değil **davranış ivmesi**; ayrılan müşteri önce yavaşlar |
| **Çoklu zaman penceresi** (1/3/6 ay) | Modele yakın–orta vade farkını öğrenme imkânı verir |
| **CatBoost native kategorikler** | `province` gibi yüksek kardinaliteli kolonlarda sızıntısız target encoding |
| **7-fold Stratified CV** | %14'lük dengesizlikte her katta oran korunur, OOF varyansı düşer |
| **Fold ortalamalı test tahmini** | 7 modelin bagging etkisi ile tek modelden daha kararlı sonuç |
| **Train medyanı ile test imputation** | Test istatistiği kullanılmaz → data leakage engellenir |
| **`auto_class_weights='Balanced'`** | Manuel sample weight yerine CatBoost'un kendi dengeleme mekanizması |
| **Tek model, ensemble yok** | Sadeliğin korunduğu, buna rağmen private skorda yükselen sağlam çözüm |

---

## Lisans

Bu proje **MIT Lisansı** ile lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakınız.

```
Copyright (c) 2025 Deniz Akyol
```
