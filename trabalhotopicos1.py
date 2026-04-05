
import string
import numpy as np
documents = [

    "O gato preto subiu no telhado para caçar aves.",

    "Cachorros grandes precisam de muito espaço para correr.",

    "O gato e o cachorro são animais domésticos populares.",

    "Aviões grandes decolam rapidamente do aeroporto.",

    "O cachorro preto correu atrás do gato pelo jardim."

]






query = "gato preto"


stopwords = ["o", "a", "e", "de", "do", "da", "no", "na", "para", "pelo", "são"]

def processamento(document):
    #! letras minusculas
    document = document.lower()

    #! tirar pontuação
    document = document.translate(str.maketrans('', '', string.punctuation))
    
    #! Para tokenização
    tokens = document.split()
    
    tokens = [t for t in tokens if t not in stopwords]
    
    return tokens

docstoken = [processamento(doc) for doc in documents]
querytoken = processamento(query)



vocabulario =  sorted(set(palavra for doc in docstoken for palavra in doc))


tfmatriz = []
tf_matrix = np.zeros((len(vocabulario), len(documents)))



for i, doc in enumerate(docstoken):
  for j in doc:
        k = vocabulario.index(j)
        tf_matrix[k][i] += 1

#print(tf_matrix)


tamanho = len(documents)

idf = []
#! calculo idf
for t in vocabulario:
    df = sum(1 for doc in docstoken if t in doc)
    idf.append(np.log(tamanho/df))
    
idf = np.array(idf)


#* TF-IDF
tfidf = tf_matrix * idf.reshape(-1,1)

    
#* vetor query 
queryvetor = np.zeros(len(vocabulario))
index = {p: i for i, p in enumerate(vocabulario)}
for i in querytoken:
    if i in index:
     queryvetor[index[i]] += 1
        
queryvetor = queryvetor * idf



def similaridade(vetor1, vetor2):
    #! produto escalar
    dot = np.dot(vetor1,vetor2)
    #!comprimento do vetor 
    norm = np.linalg.norm(vetor1) * np.linalg.norm(vetor2)  
    return dot / norm if norm != 0 else 0


scores = []

for k in range(len(documents)):
    documentov = tfidf[:,k]
    
    score = similaridade(queryvetor, documentov)
    scores.append(score)
    
    
ranking = sorted(
    [(i, score) for i, score in enumerate(scores)],
    key=lambda x: x[1],
    reverse=True
)

for i, score in ranking:
    print(f"Doc {i+1} - Score: {score:.4f}")
    print(documents[i])

