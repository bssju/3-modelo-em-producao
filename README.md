# House Prices | MLOps: API, versionamento e monitoramento local

Terceira etapa do projeto de Machine Learning desenvolvido para a competição [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) do Kaggle. O foco é operacionalizar o modelo LightGBM otimizado com Optuna, disponibilizando predições por API e estruturando o registro de experimentos, o versionamento e o monitoramento em ambiente local.

**Tecnologias:** Python · LightGBM · Scikit-learn · MLflow · FastAPI · Evidently · Docker

## Metodologia

1. **Treinamento:** pipeline de pré-processamento, engenharia de variáveis e LightGBM com os hiperparâmetros selecionados pelo Optuna. A avaliação utiliza cinco folds no conjunto de desenvolvimento (80%) e um holdout (20%); o modelo final é ajustado com todos os dados de treino.
2. **Versionamento:** registro dos hiperparâmetros, métricas, pipeline e versão do modelo no MLflow. O artefato servido pela API é vinculado ao mesmo identificador de execução e à versão registrada.
3. **Inferência:** API REST com FastAPI, validação do esquema de entrada e retorno do preço estimado em dólares, na escala original. O endpoint de predição recebe as variáveis brutas, sem exigir transformações manuais.
4. **Monitoramento:** comparação em lote dos dados de referência de treino com novos registros, utilizando Evidently. O relatório acompanha dez variáveis de entrada selecionadas e a distribuição dos preços preditos, incluindo um cenário opcional de drift simulado.
5. **Containerização:** configuração do ambiente local de rastreamento, treinamento, inferência e monitoramento com Docker Compose.

```text
Dados de treinamento
        ↓
Pré-processamento + LightGBM (Optuna)
        ↓
Avaliação (CV e holdout) + treinamento final
        ↓
MLflow: registro e versão do pipeline
        ↓
       ├──→ FastAPI: predição e identificação da versão
       └──→ Evidently: monitoramento em lote
```

## Escolha do modelo

Na segunda etapa, o LightGBM completo otimizado com Optuna apresentou RMSLE de **0,13434** no holdout e **0,12245** na submissão pública do Kaggle. Foi escolhido em vez da solução reduzida com NSGA-II por apresentar menor erro no holdout.

Esses resultados são da etapa 2; o treinamento desta etapa registra suas próprias métricas no MLflow. A API utiliza o pipeline completo, incluindo as transformações das variáveis.

## Monitoramento e validação

O monitoramento gera relatórios HTML e JSON, com a identificação da versão avaliada e a referência de treino vinculada à mesma execução. Os lotes são avaliados por CSV, sem coleta automática das requisições da API. O cenário simulado altera a distribuição de duas variáveis de área; não corresponde a uma mudança real do mercado.

Como os dados do lote não contêm os preços de venda observados, a análise identifica mudanças nas distribuições, mas não demonstra perda de desempenho preditivo. A detecção de drift pode orientar investigações e uma eventual decisão de retreinamento, não acionada automaticamente.

A API foi executada em ambiente local. Os testes de integração com dados sintéticos verificam o pipeline, a serialização e os endpoints de inferência. A validação do fluxo também contempla o registro no MLflow e a geração de relatórios de drift.

[Execução local e endpoints](EXECUCAO.md)

## Série House Prices

1. Construção do modelo base com LightGBM
2. Otimização com Optuna e NSGA-II
3. **MLOps: API, versionamento e monitoramento local** — este repositório

**Autora:** Juliana Burato · [GitHub](https://github.com/bssju)
