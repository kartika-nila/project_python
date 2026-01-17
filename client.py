import requests
import json

print("=" * 50)
print("📨 КЛИЕНТ ДЛЯ NLP СЕРВЕРА")
print("=" * 50)

# 1. Читаем тексты из файла
try:
    with open("texts.txt", "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]
    print(f"Прочитано текстов: {len(texts)}")
except:
    print("Файл texts.txt не найден")
    texts = ["Пример текста один", "Пример текста два"]

# 2. Проверяем сервер
try:
    response = requests.get("http://localhost:8000/", timeout=3)
    print("Сервер работает!")
except:
    print("Сервер не отвечает")
    print("   Запустите: python app.py")
    exit()

# 3. Тестируем TF-IDF (главный метод)
print("\n Тестирую TF-IDF...")
try:
    response = requests.post(
        "http://localhost:8000/tf-idf",
        json={"texts": texts[:3]},  # первые 3 текста
        timeout=10
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f" TF-IDF выполнен!")
        print(f"   Слов в словаре: {len(result['словарь'])}")
        print(f"   Размер матрицы: {result['размер']}")
        
        # Сохраняем результат
        with open("result_tfidf.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(" Результат сохранён в result_tfidf.json")
    else:
        print(f" Ошибка: {response.status_code}")
        
except Exception as e:
    print(f" Ошибка: {e}")

print("\n" + "=" * 50)
print(" Клиент завершил работу!")
print("=" * 50)