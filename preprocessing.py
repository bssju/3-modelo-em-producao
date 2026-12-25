"""Pré-processamento e feature engineering compartilhados com a etapa 2."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

# Colunas em que o valor ausente representa ausência da característica.
CATEGORICAS_AUSENCIA = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
    'BsmtFinType2', 'MasVnrType',
]

NUMERICAS_AUSENCIA = [
    'GarageYrBlt', 'GarageArea', 'GarageCars', 'BsmtFinSF1',
    'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath',
    'BsmtHalfBath', 'MasVnrArea',
]

# Mapeamentos para o encoding ordinal.
QUALIDADE = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}

ENCODINGS_ORDINAIS = {
    'ExterQual': QUALIDADE, 'ExterCond': QUALIDADE, 'BsmtQual': QUALIDADE, 'BsmtCond': QUALIDADE,
    'HeatingQC': QUALIDADE, 'KitchenQual': QUALIDADE, 'FireplaceQu': QUALIDADE,
    'GarageQual': QUALIDADE, 'GarageCond': QUALIDADE, 'PoolQC': QUALIDADE,
    'BsmtExposure': {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
    'BsmtFinType1': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'BsmtFinType2': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'GarageFinish': {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3},
    'Fence': {'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4},
    'Functional': {'Sal': 1, 'Sev': 2, 'Maj2': 3, 'Maj1': 4, 'Mod': 5, 'Min2': 6, 'Min1': 7, 'Typ': 8},
    'Street': {'Grvl': 0, 'Pave': 1},
    'Alley': {'None': 0, 'Grvl': 1, 'Pave': 2},
    'PavedDrive': {'N': 0, 'P': 1, 'Y': 2},
}

def adicionar_features(dados):
    # Áreas e banheiros.
    dados['TotalSF'] = dados['TotalBsmtSF'] + dados['1stFlrSF'] + dados['2ndFlrSF']
    dados['TotalBath'] = (
        dados['FullBath'] + 0.5 * dados['HalfBath']
        + dados['BsmtFullBath'] + 0.5 * dados['BsmtHalfBath']
    )
    dados['TotalPorchSF'] = (
        dados['OpenPorchSF'] + dados['EnclosedPorch']
        + dados['3SsnPorch'] + dados['ScreenPorch']
    )

    # Idade e reformas.
    dados['HouseAge'] = dados['YrSold'] - dados['YearBuilt']
    dados['YearsSinceRemod'] = dados['YrSold'] - dados['YearRemodAdd']
    dados['WasRemodeled'] = (dados['YearRemodAdd'] != dados['YearBuilt']).astype(int)
    dados['IsNew'] = (dados['YrSold'] == dados['YearBuilt']).astype(int)

    # Presença de características.
    indicadores = {
        'GarageArea': 'HasGarage',
        'TotalBsmtSF': 'HasBasement',
        'Fireplaces': 'HasFireplace',
        '2ndFlrSF': 'Has2ndFloor',
        'PoolArea': 'HasPool',
    }
    for col, nome in indicadores.items():
        dados[nome] = (dados[col] > 0).astype(int)

    return dados

class HousePreprocessor(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.mediana_bairro_ = X.groupby('Neighborhood')['LotFrontage'].median()

        # Estatísticas das colunas que precisam de imputação.
        numericas = X.select_dtypes(include='number').columns.difference(NUMERICAS_AUSENCIA)
        self.medianas_ = X[numericas].median().fillna(0)

        categoricas = X.select_dtypes(include=['object', 'category', 'string']).columns
        categoricas = categoricas.difference(CATEGORICAS_AUSENCIA)
        self.modas_ = {}
        for col in categoricas:
            moda = X[col].mode(dropna=True)
            self.modas_[col] = moda.iloc[0] if not moda.empty else 'Unknown'

        self.colunas_ = self._preparar(X).columns
        return self

    def _preparar(self, X):
        dados = X.loc[:, self.feature_names_in_].copy()

        for col in CATEGORICAS_AUSENCIA:
            dados[col] = dados[col].astype(object).fillna('None')

        for col in NUMERICAS_AUSENCIA:
            dados[col] = dados[col].fillna(0)

        dados['LotFrontage'] = dados['LotFrontage'].fillna(
            dados['Neighborhood'].map(self.mediana_bairro_)
        )

        for col, mediana in self.medianas_.items():
            dados[col] = dados[col].fillna(mediana)

        for col, moda in self.modas_.items():
            dados[col] = dados[col].astype(object).fillna(moda)

        for col, mapa in ENCODINGS_ORDINAIS.items():
            dados[col] = dados[col].astype(object).map(mapa).fillna(-1).astype(int)

        dados = adicionar_features(dados)
        return pd.get_dummies(dados, dtype=float)

    def transform(self, X):
        check_is_fitted(self, 'colunas_')

        # Categorias inéditas não criam colunas na validação ou no teste.
        dados = self._preparar(X).reindex(columns=self.colunas_, fill_value=0).astype(float)

        if dados.isna().any().any():
            raise ValueError('Valores ausentes após o pré-processamento.')

        return dados

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'colunas_')
        return self.colunas_.to_numpy(dtype=object)
