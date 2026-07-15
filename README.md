# E-commerce Delivery Latency Analysis: Advanced Normality Pipeline

A production-ready logistics optimization and feature engineering pipeline designed to audit statistical skewness in continuous fulfillment windows, isolate transit timeline anomalies, and mathematically reshape data structures into a clean normal distribution for predictive AI engines.

---

## 🎯 The WWH Framework

* **WHY:** Predictive fulfillment systems rely heavily on variables following a symmetric Normal Distribution. However, supply chain data is naturally right-skewed because transit roadblocks (customs holds, extreme weather, system sorting failures) create a long tail of extreme delays. If you feed raw logistics timelines directly to a machine learning engine, it becomes heavily biased by these outlier events. This pipeline acts as a distribution shield, ensuring predictive AI maps realistic delivery windows for everyday customers.
* **WHAT:** An engineering pipeline that computes exact skewness coefficients across operational timelines, profiles structural departures from normality using advanced diagnostic visuals, and applies advanced logarithmic scaling arrays to compress extreme tail variance.
* **HOW:** Engineered using a modular Python setup:
    * **Pandas & NumPy:** For managing core transactions and executing array-wide data compression using natural algorithms.
    * **SciPy (`scipy.stats`):** For executing diagnostic mathematical proofs, specifically generating Quantile-Quantile (Q-Q) coordinates against ideal distribution models.
    * **Seaborn & Matplotlib:** For deploying live, multi-panel data visualization verification dashboards.

---

## 🛠️ Core Pipeline Architecture

### 1. Supply Chain Skewness Audit
The engine passes continuous shipping metrics through a `.skew()` evaluation. Metrics scoring higher than `1.0` dynamically trigger automated alerts, flagging the column as statistically unsafe for linear or gradient-based modeling due to outlier distortion.

### 2. Dual-Panel Visual Profiling
To visually diagnose empirical structural behavior, the system renders a paired dashboard:
* **KDE Frequency Histogram:** Maps the steep, left-heavy wave configuration of actual operational latency.
* **Quantile-Quantile (Q-Q) Plot:** Maps empirical values directly onto a standard reference baseline, visually isolating operational abnormalities via severe geometric deviations (the "banana" effect).

### 3. Logarithmic Scaling Shield
To force the feature structure into a symmetric layout, the pipeline executes an `np.log()` transformation. The function compresses the massive operational timeline gap between standard fulfillment speeds and rare shipping bottlenecks, pulling the distribution back into a uniform bell curve.

---

## 📊 Technical Results Summary

* **Raw Logistics Skewness:** `~1.8385` *(Highly non-normal, skewed operational wave structure)*
* **Post-Transformation Skewness:** `~0.0384` *(Highly optimized, near-perfect symmetric bell curve alignment)*
* **Model Readiness Status:** Confirmed via strict Q-Q tracking convergence, entirely removing structural bias before downstream pipeline handoff.
