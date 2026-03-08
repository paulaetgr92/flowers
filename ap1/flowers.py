import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt


iris = load_iris()

dados = pd.read_csv("iris.csv", sep=";")


print("Dataset original:")
print(dados.shape)


print("\nVerificando valores nulos (isna()):")
print(dados.isna())

print("\nContagem de nulos por coluna:")
print(dados.isna().sum())


print("\nValores não-nulos por coluna:")
print(dados.count())
iris = load_iris(as_frame=True)
df = iris.frame

df['species'] = df['target'].map(dict(enumerate(iris.target_names)))


freq_absoluta = df['species'].value_counts()
freq_relativa = df['species'].value_counts(normalize=True)

tabela_frequencia = pd.DataFrame({
    'Frequência Absoluta': freq_absoluta,
    'Frequência Relativa': freq_relativa
})

print(tabela_frequencia)



media = df.mean(numeric_only=True)
mediana = df.median(numeric_only=True)
desvio_padrao = df.std(numeric_only=True)
variancia = df.var(numeric_only=True)


resumo = pd.DataFrame({
    'Média': media,
    'Mediana': mediana,
    'Desvio Padrão': desvio_padrao,
    'Variância': variancia
})

media_petala = df.groupby('species')['petal length (cm)'].mean()
maior_especie = media_petala.idxmax()

print(media_petala)
print(f"A espécie {maior_especie} possui a maior pétala em média.")



contagem = df['species'].value_counts()


contagem.plot(kind='bar')

plt.title("Contagem de Espécies")
plt.xlabel("Espécies")
plt.ylabel("Quantidade")
plt.show()


contagem = df['species'].value_counts()

plt.pie(contagem, labels=contagem.index, autopct='%1.1f%%')

plt.title("Proporção das Espécies")
plt.show()

df['petal length (cm)'].hist(bins=20)

plt.title("Distribuição do Comprimento da Pétala")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequência")
plt.show()

print(resumo)