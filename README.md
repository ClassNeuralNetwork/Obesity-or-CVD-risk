# Classificação de níveis de obesidade com redes neurais (MLP)

Rede neural do tipo Perceptron Multicamadas (MLP) que classifica o nível de obesidade de uma pessoa em **7 classes**, a partir de hábitos alimentares, estilo de vida e dados antropométricos. O modelo atingiu **94 % de acurácia** nos dados de teste e acertou todos os casos de **Obesidade Tipo III**, a classe de maior risco.

Este repositório acompanha o artigo *"Classificação de Níveis de Obesidade através de Redes Neurais Multicamadas: Uma Abordagem Baseada em Hábitos de Vida e Dados Antropométricos"*, desenvolvido na Universidade Federal Rural do Semi-Árido (UFERSA).

## Motivação

A obesidade é um dos principais fatores de risco para doenças cardiovasculares (DCV), diabetes e outras síndromes metabólicas. O diagnóstico clínico costuma se basear só no Índice de Massa Corporal (IMC), que não considera os hábitos de vida do paciente. Este projeto trata o problema como uma **classificação supervisionada multiclasse** e usa variáveis não invasivas e fáceis de coletar, com foco em reduzir erros nas categorias mais graves.

## Dataset

[Obesity or CVD risk (Classify/Regressor/Cluster)](https://www.kaggle.com/datasets/aravindpcoder/obesity-or-cvd-risk-classifyregressorcluster/data), no Kaggle.

Os dados vêm de um questionário online respondido por pessoas do México, do Peru e da Colômbia, com idades entre 14 e 61 anos. São **2111 registros** e **17 atributos** (Palechor & de la Hoz Manotas, 2019).

| Grupo | Atributos |
|---|---|
| Antropométricos e pessoais | `Gender`, `Age`, `Height`, `Weight`, `family_history_with_overweight` |
| Hábitos alimentares | `FAVC` (alimentos muito calóricos), `FCVC` (vegetais), `NCP` (refeições principais), `CAEC` (comer entre refeições), `CH2O` (água), `SCC` (monitora calorias) |
| Estilo de vida | `SMOKE` (fumo), `FAF` (atividade física), `TUE` (uso de dispositivos), `CALC` (álcool), `MTRANS` (meio de transporte) |
| **Alvo** | `NObeyesdad`: 7 classes, de Peso Insuficiente a Obesidade Tipo III |

> O arquivo CSV **não** está neste repositório. Baixe-o do Kaggle e salve com o nome `obesity_data.csv` na mesma pasta do script.

## Metodologia

### Pré-processamento

1. **Label Encoding** da variável alvo: as 7 classes viram inteiros de 0 a 6.
2. **One-Hot Encoding** das variáveis categóricas de entrada, com `drop_first=True` (k − 1 colunas por variável, evitando colinearidade).
3. **Divisão** em 80 % para treino e 20 % para teste (`random_state=42`).
4. **Padronização** com `StandardScaler` (média 0 e desvio padrão 1), ajustado só nos dados de treino.

### Arquitetura

| Camada | Neurônios | Ativação |
|---|---|---|
| Densa (oculta 1) | 64 | ReLU |
| Dropout | 20 % | — |
| Densa (oculta 2) | 32 | ReLU |
| Densa (saída) | 7 | Softmax |

### Treinamento

| Parâmetro | Valor |
|---|---|
| Otimizador | Adam |
| Função de custo | Sparse Categorical Crossentropy |
| Épocas | 150 |
| Batch size | 32 |
| Validação | 20 % dos dados de treino (holdout) |

## Resultados

Acurácia global nos dados de teste: **94 %**.

| Classe | Precisão | Revocação | F1-Score |
|---|---|---|---|
| Peso Insuficiente | 0,95 | 0,98 | 0,96 |
| Peso Normal | 0,92 | 0,89 | 0,90 |
| Sobrepeso Grau I | 0,86 | 0,89 | 0,88 |
| Sobrepeso Grau II | 0,94 | 0,92 | 0,93 |
| Obesidade Tipo I | 0,97 | 0,97 | 0,97 |
| Obesidade Tipo II | 0,98 | 0,97 | 0,97 |
| Obesidade Tipo III | **1,00** | **1,00** | **1,00** |

### Matriz de confusão

Linhas: classe real. Colunas: classe prevista.

| Real \ Previsto | Peso Insuf. | Peso Normal | Obes. I | Obes. II | Obes. III | Sobrep. I | Sobrep. II |
|---|---|---|---|---|---|---|---|
| **Peso Insuficiente** | **55** | 1 | 0 | 0 | 0 | 0 | 0 |
| **Peso Normal** | 3 | **55** | 0 | 0 | 0 | 4 | 0 |
| **Obesidade Tipo I** | 0 | 0 | **76** | 1 | 0 | 0 | 1 |
| **Obesidade Tipo II** | 0 | 0 | 2 | **56** | 0 | 0 | 0 |
| **Obesidade Tipo III** | 0 | 0 | 0 | 0 | **63** | 0 | 0 |
| **Sobrepeso Grau I** | 0 | 4 | 0 | 0 | 0 | **50** | 2 |
| **Sobrepeso Grau II** | 0 | 0 | 0 | 0 | 0 | 4 | **46** |

A maior parte dos erros ocorre entre classes vizinhas, principalmente entre **Peso Normal** e **Sobrepeso Grau I**. Isso é esperado, porque pessoas no limite entre as duas faixas têm hábitos muito parecidos. Na **Obesidade Tipo III** não houve nenhum falso negativo.

> Os pesos da rede começam com valores aleatórios. Por isso, ao rodar de novo, os números podem variar um pouco.

## Como executar

O script foi exportado do Google Colab, e o jeito mais simples de rodar é no **Colab** ou no **Jupyter Notebook**:

1. Baixe o dataset do Kaggle e salve como `obesity_data.csv`.
2. Envie o CSV para o ambiente (no Colab, pelo painel *Arquivos*).
3. Cole e execute o código de `obesity_or_cvd_risk.py`.

Para rodar localmente, instale as dependências:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
```

> O script usa a função `display()`, que só existe em notebooks. Para rodar com `python obesity_or_cvd_risk.py`, troque `display(dados.head())` por `print(dados.head())`.

## Limitações

- Boa parte dos dados é **autorrelatada** (consumo de álcool, calorias, atividade física) e está sujeita a viés de percepção.
- Os dados vêm de **México, Peru e Colômbia**. O desempenho pode cair em populações com dietas e perfis genéticos muito diferentes.

## Trabalhos futuros

- Disponibilizar o modelo treinado em uma **API** ou **aplicativo móvel**, para que nutricionistas e médicos obtenham a previsão em tempo real durante a consulta.

## Estrutura do repositório

```
Obesity-or-CVD-risk/
├── obesity_or_cvd_risk.py   # pré-processamento, treino e avaliação da rede
├── README.md
└── .gitignore
```

## Autores

- **Miqueias Nilton de Araujo**, UFERSA
- **Rosana C. B. Rego**, Departamento de Engenharias e Tecnologia, UFERSA

## Referência do dataset

PALECHOR, F. M.; DE LA HOZ MANOTAS, A. *Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico*. **Data in Brief**, v. 25, 104344, 2019.
