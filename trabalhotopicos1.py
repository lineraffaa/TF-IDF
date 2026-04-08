import string
import numpy as np
from collections import defaultdict
        
from math import log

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


vocab_index = {palavra: idx for idx, palavra in enumerate(vocabulario)}

vetor = [0] * len(vocab_index)

tf_matrix = defaultdict(lambda: defaultdict(int))

for i, frase in enumerate(docstoken):
    for palavra in frase:
            j = vocab_index[palavra]
            tf_matrix[i][j] += 1 
            vetor[j] += 1
              
            
for i, f in enumerate(docstoken):
    for palavra in f: 
        j = vocab_index[palavra]
        tam = len(f)
        tf_matrix[i][j] = tf_matrix[i][j] / tam

               
idf = [0] * len(vocab_index)       
#! calculo IDF 
for i, doc in enumerate(docstoken):
    for palavra in doc:

        j = vocab_index[palavra]
        idf[j] = log(len(docstoken)/vetor[j])
        


# !TF-iDF

matriz = defaultdict(lambda: defaultdict(int))
resultado = defaultdict(lambda: defaultdict(int))
for i, doc in enumerate(docstoken):
    for palavra in querytoken:
        j = vocab_index[palavra]
        matriz[i][j] = tf_matrix[i][j] * idf[j]
    resultado[i] = sum(matriz[i].values())
 
 
resultado = sorted(resultado.items(), key=lambda x: x[1], reverse=True)
for i, secore in resultado:
  
    print(docstoken[i], "frase")
    print(secore, "score")