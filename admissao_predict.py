import numpy as np
from keras.models import load_model

#Carregando o modelo
modelo = load_model('modelo_treinado.keras')

#Lista para armazenar os valores inseridos
valores_entrada = []

#Solicitar os dados ao usuário
features = [
    'GRE Score (260 a 340): ', 
    'TOEFL Score (0 a 120): ', 
    'University Rating (1 a 5): ', 
    'SOP (1 a 5): ', 
    'LOR (1 a 5): ', 
    'CGPA (0.0 a 10.0): ', 
    'Research (0 = Não, 1 = Sim): '
]

for feature in features:
    while True:
        try:
            valor = float(input(f"Digite: {feature}"))
            if feature == 'Research (0 = Não, 1 = Sim): ' and valor not in [0, 1]:
                print("Valor inválido! Insira 0 ou 1.")
            else:
                valores_entrada.append(valor)
                break
        except ValueError:
            print("Valor inválido! Digite um número.")

#Convertendo a lista de valores para um array numpy
entrada_array = np.array(valores_entrada).reshape(1, -1)

#Gerando a previsão
probabilidade_admissao = modelo.predict(entrada_array)[0][0]

#Exibindo a chance de admissão
print(f"A chance de admissão é de {probabilidade_admissao * 100:.2f}%")

