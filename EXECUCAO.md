# Execução local

Baixe os arquivos `train.csv` e `test.csv` da [competição House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), após aceitar as regras de acesso, e coloque-os na pasta `data/` na raiz do repositório. Os dados e modelos treinados não são versionados no Git.

## Docker Compose

Com Docker e Docker Compose instalados, execute na raiz do projeto:

```bash
docker compose up -d --build mlflow
docker compose run --rm train
docker compose up -d api
```

- MLflow: http://localhost:5000
- FastAPI (Swagger): http://localhost:8000/docs
- Status e versão do modelo: http://localhost:8000/health
- Esquema de entrada: http://localhost:8000/schema

O treinamento gera `models/model.joblib`, `models/submission_optuna.csv`, `models/example_request.json` e `monitoring/reference_<run_id>.csv`. O MLflow guarda o pipeline na escala log1p do alvo; a API aplica a inversão com expm1 e retorna o preço em dólares. Apenas carregue artefatos produzidos por treinamento confiável.

### Predição

Use o exemplo gerado pelo treinamento no Swagger ou no terminal:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @models/example_request.json
```

A resposta contém `predicted_price_usd`, `model_version` e `run_id`. Campos ausentes ou extras geram erro 422. Campos categóricos aceitam texto ou null; campos numéricos, números ou null.

Em caso de novo treinamento, reinicie a API para carregar o novo artefato:

```bash
docker compose restart api
```

### Monitoramento

```bash
docker compose run --rm train python -m monitoring.drift
docker compose run --rm train python -m monitoring.drift --simulate
```

O primeiro comando compara treino e teste do Kaggle; o segundo introduz uma alteração artificial em duas variáveis. Para avaliar outro lote, coloque o CSV na pasta `data/` e use `--current /app/data/novo_lote.csv`. Abra os relatórios HTML em `monitoring/`; os JSONs correspondentes podem ser analisados programaticamente.

Para parar os serviços, execute `docker compose down`. O volume do MLflow é preservado.

## Alternativa sem Docker

Em um ambiente Python 3.12, instale as dependências com `pip install -r requirements.txt`.

Em um terminal, inicie o MLflow:

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlflow_artifacts
```

Em outro terminal, execute o treinamento e inicie a API:

```bash
python train.py
uvicorn main:app --host 127.0.0.1 --port 8000
```

Rode `python -m monitoring.drift` para gerar os relatórios e `python -m unittest tests.test_pipeline` para os testes sintéticos.
