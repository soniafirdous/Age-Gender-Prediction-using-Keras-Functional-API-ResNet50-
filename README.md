# 🧠 Age & Gender Prediction using Keras Functional API (ResNet50)

A **multi-task deep learning project** that predicts **age (regression)** and **gender (binary classification)** from face images using **Keras Functional API** and **ResNet50** as a pretrained backbone.

---

## 📌 Project Overview

This project demonstrates how to build a **non‑sequential neural network** using the **Functional API** to solve two related tasks simultaneously:

* 👶 **Age Prediction** (Regression)
* 🚻 **Gender Classification** (Male / Female)

Both tasks share the same feature extractor, enabling **efficient learning through shared representations**.

---

## 🚀 Why Functional API?

The Functional API is ideal when:

* A model has **multiple outputs**
* Layers are **shared** between tasks
* The architecture is **not strictly sequential**

This project is a practical example of **multi‑task learning** using Functional API.

---

## 🗂 Dataset

**UTKFace Dataset** (from Kaggle)

Each image filename encodes labels:

```
age_gender_race_date.jpg
```

Example:

```
25_1_0_201701.jpg
```

* `age` → Regression target
* `gender` → 0 = Male, 1 = Female

---

## 🧩 Model Architecture

```
Input Image (200×200×3)
        ↓
ResNet50 (Pretrained, no top layers)
        ↓
Shared Dense Layers
        ↓
   ┌───────────────┬
   ↓               ↓               
Age Output      Gender Output
(Linear)        (Sigmoid)
```

---

## ⚙️ Technologies Used

* Python
* TensorFlow / Keras
* Functional API
* ResNet50 (Transfer Learning)
* ImageDataGenerator
* Pandas, NumPy

---

## 🧪 Training Details

* Optimizer: **Adam**
* Loss Functions:

  * Age → Mean Squared Error (MSE)
  * Gender → Binary Crossentropy
* Metrics:

  * Age → MAE
  * Gender → Accuracy

---

## 📊 Results (Initial Training)

* **Age MAE**: ~15–20 years
* **Gender Accuracy**: ~50–52%

> Gender accuracy is low due to frozen backbone and equal loss weighting.

---

## 🔧 Future Improvements

* Unfreeze top layers of ResNet50
* Apply loss weighting for gender
* Normalize age values
* Use GlobalAveragePooling instead of Flatten
* Train for more epochs

---
## 🙋‍♀️Author

Sonia Firdous
soniafirdous1985@gmail.com
