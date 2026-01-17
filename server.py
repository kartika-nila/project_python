from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
import nltk

# ========== ПРОСТАЯ ЗАГРУЗКА NLTK ==========
try:
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('maxent_ne_chunker')
    nltk.download('words')
    nltk.download('wordnet')
    print(" NLTK данные загружены")
except:
    print(" Ошибка загрузки NLTK, но продолжим")

# ========== СОЗДАНИЕ СЕРВЕРА ==========
app = FastAPI(title="NLP Сервер")

# ========== МОДЕЛЬ ДЛЯ ТЕКСТОВ ==========
class TextRequest(BaseModel):
    texts: List[str]  # список текстов для обработки

# ========== ГЛАВНАЯ СТРАНИЦА ==========
@app.get("/")
def home():
    return {
        "message": "Сервер работает",
        "методы": [
            "POST /tf-idf - TF-IDF анализ",
            "POST /bag-of-words - Мешок слов", 
            "POST /lsa - LSA анализ",
            "POST /word2vec - Word2Vec",
            "POST /text_nltk/tokenize - Разбить на слова",
            "POST /text_nltk/stem - Стемминг",
            "POST /text_nltk/lemmatize - Лемматизация",
            "POST /text_nltk/pos - Части речи",
            "POST /text_nltk/ner - Сущности"
        ]
    }

# ========== TF-IDF НА NUMPY ==========
@app.post("/tf-idf")
def tf_idf(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    # 1. Разбиваем тексты на слова
    docs_words = [text.lower().split() for text in request.texts]
    
    # 2. Находим все уникальные слова
    all_words = set()
    for words in docs_words:
        all_words.update(words)
    
    vocab = sorted(list(all_words))
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    
    # 3. Считаем TF (частота слова в документе)
    tf_matrix = np.zeros((len(docs_words), len(vocab)))
    for i, words in enumerate(docs_words):
        for word in words:
            if word in word_to_idx:
                tf_matrix[i, word_to_idx[word]] += 1
        if len(words) > 0:
            tf_matrix[i] = tf_matrix[i] / len(words)  # нормализация
    
    # 4. Считаем IDF (важность слова)
    docs_with_word = np.sum(tf_matrix > 0, axis=0)
    idf = np.log(len(docs_words) / (docs_with_word + 0.0001)) + 1
    
    # 5. TF-IDF = TF × IDF
    tfidf = tf_matrix * idf
    
    return {
        "словарь": vocab,
        "матрица_tfidf": tfidf.tolist(),
        "размер": list(tfidf.shape)
    }

# ========== BAG OF WORDS НА NUMPY ==========
@app.post("/bag-of-words")
def bag_of_words(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    # 1. Разбиваем тексты на слова
    docs_words = [text.lower().split() for text in request.texts]
    
    # 2. Находим все уникальные слова
    all_words = set()
    for words in docs_words:
        all_words.update(words)
    
    vocab = sorted(list(all_words))
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    
    # 3. Создаём матрицу (документы × слова)
    bow_matrix = np.zeros((len(docs_words), len(vocab)), dtype=int)
    for i, words in enumerate(docs_words):
        for word in words:
            if word in word_to_idx:
                bow_matrix[i, word_to_idx[word]] += 1
    
    return {
        "словарь": vocab,
        "матрица_bow": bow_matrix.tolist(),
        "размер": list(bow_matrix.shape)
    }

# ========== LSA (ИЗ SKLEARN) ==========
@app.post("/lsa")
def lsa(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    # 1. Создаём TF-IDF матрицу
    vectorizer = TfidfVectorizer(max_features=50)
    tfidf_matrix = vectorizer.fit_transform(request.texts)
    
    # 2. Применяем LSA (упрощённый анализ)
    n_components = min(5, len(request.texts) - 1, tfidf_matrix.shape[1])
    if n_components < 1:
        n_components = 1
    
    svd = TruncatedSVD(n_components=n_components)
    lsa_matrix = svd.fit_transform(tfidf_matrix)
    
    return {
        "матрица_lsa": lsa_matrix.tolist(),
        "объяснённая_дисперсия": svd.explained_variance_ratio_.tolist(),
        "размер": list(lsa_matrix.shape)
    }

# ========== WORD2VEC (УПРОЩЁННЫЙ) ==========
@app.post("/word2vec")
def word2vec(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    # Упрощённая версия (CountVectorizer вместо Word2Vec)
    vectorizer = CountVectorizer(max_features=50)
    vectors = vectorizer.fit_transform(request.texts)
    
    return {
        "словарь": vectorizer.get_feature_names_out().tolist(),
        "векторы": vectors.toarray().tolist(),
        "размер": list(vectors.shape)
    }

# ========== NLTK: ТОКЕНИЗАЦИЯ ==========
@app.post("/text_nltk/tokenize")
def tokenize(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    from nltk.tokenize import word_tokenize, sent_tokenize
    
    results = []
    for text in request.texts:
        words = word_tokenize(text)
        sentences = sent_tokenize(text)
        results.append({
            "текст": text[:100] + ("..." if len(text) > 100 else ""),
            "слова": words,
            "предложения": sentences
        })
    
    return {"результаты": results}

# ========== NLTK: СТЕММИНГ ==========
@app.post("/text_nltk/stem")
def stem(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
    
    stemmer = PorterStemmer()
    results = []
    
    for text in request.texts:
        words = word_tokenize(text)
        stemmed = [stemmer.stem(word) for word in words]
        results.append({
            "исходные": words,
            "упрощённые": stemmed
        })
    
    return {"результаты": results}

# ========== NLTK: ЛЕММАТИЗАЦИЯ ==========
@app.post("/text_nltk/lemmatize")
def lemmatize(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    
    lemmatizer = WordNetLemmatizer()
    results = []
    
    for text in request.texts:
        words = word_tokenize(text)
        lemmas = [lemmatizer.lemmatize(word) for word in words]
        results.append({
            "исходные": words,
            "леммы": lemmas
        })
    
    return {"результаты": results}

# ========== NLTK: ЧАСТИ РЕЧИ ==========
@app.post("/text_nltk/pos")
def pos(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    from nltk.tokenize import word_tokenize
    from nltk import pos_tag
    
    results = []
    for text in request.texts:
        words = word_tokenize(text)
        tags = pos_tag(words)
        
        # Преобразуем в удобный формат
        pos_list = []
        for word, tag in tags:
            pos_list.append({"слово": word, "тег": tag})
        
        results.append({
            "слова": words,
            "части_речи": pos_list
        })
    
    return {"результаты": results}

# ========== NLTK: СУЩНОСТИ ==========
@app.post("/text_nltk/ner")
def ner(request: TextRequest):
    if not request.texts:
        raise HTTPException(400, "Нет текстов")
    
    from nltk.tokenize import word_tokenize
    from nltk import pos_tag, ne_chunk
    
    results = []
    for text in request.texts:
        words = word_tokenize(text)
        tags = pos_tag(words)
        
        # Находим именованные сущности
        tree = ne_chunk(tags)
        entities = []
        
        for subtree in tree:
            if hasattr(subtree, 'label'):
                entity_text = ' '.join([word for word, pos in subtree.leaves()])
                entities.append({
                    "сущность": entity_text,
                    "тип": subtree.label()
                })
        
        results.append({
            "текст": text[:100] + ("..." if len(text) > 100 else ""),
            "сущности": entities
        })
    
    return {"результаты": results}

# ========== ЗАПУСК СЕРВЕРА ==========
if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print(" NLP сервер запускается...")
    print(" http://localhost:8000")
    print(" http://localhost:8000/docs")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)