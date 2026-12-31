# Product Category Classifier

Clasificator de produse pe categorii folosind `TF-IDF` (n-grame 1-2), caracteristici numerice derivate din titlu (`title_len`, `word_count`, `digit_count`, `special_count`, `upper_ratio`, `max_word_len`, `Merchant Rating`, `Number_of_Views`) și `LinearSVC`.

## Set de date și preprocesare
- Sursă: `IMLP6_TASK_03-products.csv`
- Curățare: eliminarea rândurilor fără `Product Title` sau `Category Label`, normalizarea spațiilor și filtrarea claselor cu cel puțin 2 exemple.
- Split: 80% train / 20% test, stratificat (`random_state=42`).

## Rezultate (test split)
- **Accuracy:** 0.9594
- **F1 weighted:** 0.9559

## Structura proiectului
- `train_model.py` — preprocesează datele, antrenează modelul `LinearSVC` și salvează `product_classifier.pkl`
- `predict_category.py` — script CLI interactiv pentru predicția categoriei pe baza titlului
- `product_classification.ipynb` — notebook de explorare și experimentare

## Rulare locală
```bash
python train_model.py
python predict_category.py