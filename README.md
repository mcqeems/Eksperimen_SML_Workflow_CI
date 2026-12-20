# Eksperimen_SML_Workflow_CI (Kriteria 3 — Advance)

Repository Workflow CI menggunakan **MLflow Project** dan **GitHub Actions** untuk melakukan retraining model secara otomatis, menyimpan artefak model ke GitHub, serta membangun dan mengunggah Docker image menggunakan `mlflow models build-docker` ke Docker Hub.

## Struktur Repository
```
Eksperimen_SML_Workflow_CI/
├── .github/workflows/ci.yml
├── MLProject/
│   ├── MLProject
│   ├── conda.yaml
│   ├── modelling.py
│   ├── online_shoppers_preprocessing/
│   │   ├── train_preprocessed.csv
│   │   └── test_preprocessed.csv
│   └── docker_hub.txt
└── saved_model_artifacts/        # Artefak model tersimpan otomatis oleh CI
```

## Tautan Docker Hub
https://hub.docker.com/r/mcqeems/online-shoppers-model
