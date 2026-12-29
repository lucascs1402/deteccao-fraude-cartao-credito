# Detecção de Fraude em Cartão de Crédito

Projeto prático de Machine Learning voltado para a detecção de fraudes em transações reais de cartão de crédito, com foco em **tratamento de dados desbalanceados**, **escolha correta de métricas**, **ajuste de limiar** e **explicabilidade com SHAP**.

## 1. O Problema e por que o Desbalanceamento Muda a Avaliação
A base de dados (`creditcard.csv`) é lida diretamente da URL oficial do TensorFlow (sem subir o arquivo CSV para o repositório, pois ultrapassa 100 MB).  
- **99,83%** das transações são normais (`Class = 0`).
- **0,17%** das transações são fraudes (`Class = 1`).

Nesse cenário, a **acurácia engana**: um modelo que prevê "não é fraude" para tudo acerta 99,83% das vezes e não detecta nenhuma fraude. Por isso, a avaliação foca na classe de fraude (`1`):
- **Recall:** quantas fraudes reais o modelo conseguiu capturar (evita prejuízo financeiro).
- **Precisão:** das transações marcadas como fraude, quantas eram realmente fraude (evita bloqueio indevido).
- **F1-Score:** equilíbrio entre precisão e recall.
- **Curva Precisão-Recall (PR-AUC):** mais informativa que a curva ROC em bases altamente desbalanceadas.

## 2. Preparação dos Dados
- Criação da variável `Amount_log` com `np.log1p(Amount)` para reduzir a assimetria de valores extremos.
- Padronização com `StandardScaler` dentro de um `Pipeline` do scikit-learn para evitar vazamento de dados (*data leakage*).
- Separação entre treino e teste (`80/20`) com `stratify=y` para manter a proporção original de 0,17% de fraudes em ambos os conjuntos.

## 3. Comparação entre os Modelos
Foram treinados e comparados três modelos (com foco na classe de fraude `1`):
- **Regressão Logística** (`class_weight='balanced'`) — *baseline*.
- **Random Forest** (`class_weight='balanced'`).
- **XGBoost** (`scale_pos_weight` ajustado pela razão entre classes).

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística | *(preencher com a saída do Colab)* | *(...)* | *(...)* | *(...)* |
| Random Forest | *(preencher)* | *(...)* | *(...)* | *(...)* |
| XGBoost | *(preencher)* | *(...)* | *(...)* | *(...)* |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- **Ajuste de limiar:** a redução do limiar padrão de `0.5` para `0.3` prioriza o aumento do **recall**, capturando mais fraudes ao custo de um leve aumento em falsos positivos.
- **GridSearchCV:** otimização de hiperparâmetros da Regressão Logística priorizando `recall` (`cv=3`).
- **SHAP:** o `TreeExplainer` sobre o XGBoost permitiu identificar quais componentes (principalmente variáveis transformadas por PCA como `V14`, `V4`, `V12`, `V10`, entre outras exibidas no gráfico) mais empurraram cada transação para a classificação de fraude.

## 5. O que foi adaptado em relação à referência
- Encapsulamento completo do `ColumnTransformer` + `StandardScaler` + estimador em `Pipeline` para garantir zero vazamento de dados.
- Comparação direta dos limiares `0.5` e `0.3` com matriz de confusão e métricas da classe minoritária.
- Uso de amostra controlada no SHAP (`TreeExplainer`) para manter a execução rápida e reprodutível no Google Colab, além do gráfico *waterfall* explicando uma fraude real individual.

## Como Executar
Abra o notebook `deteccao_fraude_cartao_credito.ipynb` no Google Colab e execute **Ambiente de execução > Reiniciar e executar tudo**. Todas as saídas (tabelas e gráficos) já estão salvas no notebook.
