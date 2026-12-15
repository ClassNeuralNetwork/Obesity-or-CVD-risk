import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

dados = pd.read_csv('obesity_data.csv')

display(dados.head())

print(dados.isnull().sum())

# 1. Separar as variáveis preditoras (entrada) da variável alvo (saida_desejada)
entrada = dados.drop('NObeyesdad', axis=1) # Todas as colunas exceto o nível de obesidade
saida_desejada = dados['NObeyesdad']              # O que queremos prever

# 2. Codificar a variável alvo (saida_desejada)
# Transforma as categorias de texto (ex: "Normal_Weight") em números (0, 1, 2...)
encoder = LabelEncoder()
saida_encoded = encoder.fit_transform(saida_desejada)
num_classes = len(np.unique(saida_encoded)) # Guardamos o número de classes para a saída da rede

# 3. Transformar variáveis categóricas de entrada em numéricas (One-Hot Encoding)
# Isso cria colunas binárias para variáveis de texto (ex: Gender_Male, Gender_Female)
entrada_encoded = pd.get_dummies(entrada, drop_first=True)

# 4. Dividir os dados em treino (80%) e teste (20%)
entrada_treino, entrada_teste, saida_treino, saida_teste = train_test_split(entrada_encoded, saida_encoded, test_size=0.2, random_state=42)

# 5. Normalizar os dados (Escalonamento)
# Redes neurais aprendem muito melhor se os dados estiverem na mesma escala (média 0 e desvio padrão 1)
scaler = StandardScaler()
entrada_treino_scaled = scaler.fit_transform(entrada_treino)
entrada_teste_scaled = scaler.transform(entrada_teste)

model = Sequential()

# Camada de Entrada + 1ª Camada Oculta
# input_shape deve corresponder ao número de colunas (features) da nossa entrada
model.add(Dense(64, activation='relu', input_shape=(entrada_treino_scaled.shape[1],)))

# Dropout para evitar overfitting (desliga aleatoriamente 20% dos neurônios no treino)
model.add(Dropout(0.2))

# 2ª Camada Oculta
model.add(Dense(32, activation='relu'))

# Camada de Saída
# Usamos 'softmax' porque é uma classificação multiclasse (vai nos dar a probabilidade de cada classe)
model.add(Dense(num_classes, activation='softmax'))

# Resumo da arquitetura criada
model.summary()

# Compilação
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Treinamento
# epochs: número de vezes que o modelo vai ver o dataset inteiro
# validation_split: usa 20% dos dados de treino para validar a cada época e não viciar (overfitting)
history = model.fit(entrada_treino_scaled, saida_treino, epochs=150, batch_size=32, validation_split=0.2)

# Avaliar nos dados de teste
loss, accuracy = model.evaluate(entrada_teste_scaled, saida_teste)
print(f"\nAcurácia nos dados de teste: {accuracy * 100:.2f}%")

# Plotar o histórico de aprendizado (Acurácia)
plt.plot(history.history['accuracy'], label='Acurácia no Treino')
plt.plot(history.history['val_accuracy'], label='Acurácia na Validação')
plt.title('Evolução da Acurácia do Modelo')
plt.ylabel('Acurácia')
plt.xlabel('Épocas')
plt.legend()
plt.show()

# Fazer previsões com os dados de teste
saida_predita_probabilidades = model.predict(entrada_teste_scaled)
# Pegar a classe com maior probabilidade
saida_predita = np.argmax(saida_predita_probabilidades, axis=1)

# Gerar a matriz
cm = confusion_matrix(saida_teste, saida_predita)

# Plotar a matriz visualmente
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title('Matriz de Confusão')
plt.ylabel('Classe Real')
plt.xlabel('Classe Prevista')
plt.show()

print(classification_report(saida_teste, saida_predita, target_names=encoder.classes_))