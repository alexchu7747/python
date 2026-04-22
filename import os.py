import os
import re
import requests
from collections import Counter
from tqdm import tqdm
import spacy

# =========================
# 0. 初始化 NLP
# =========================
nlp = spacy.load("pt_core_news_sm")

# =========================
# 1. 配置
# =========================
DATA_DIR = "data"
RAW_FILE = os.path.join(DATA_DIR, "raw_corpus.txt")
OUTPUT_FILE = os.path.join(DATA_DIR, "top_words.txt")

NOISE_WORDS = {
    "né", "tipo", "ah", "oh", "hã", "é", "ok", "uh", "tá", "tô"
}

# =========================
# 2. （示例）数据下载
#    ⚠️ 你可以替换成 OpenSubtitles / YouTube / 本地文件
# =========================
def download_sample_corpus():
    os.makedirs(DATA_DIR, exist_ok=True)

    # 示例语料（你应该替换成真实大规模语料）
    sample_text = """
    oi tudo bem como você está
    eu tô bem obrigado né
    acho que sim mas não tenho certeza
    vamos ver depois tipo amanhã
    você pode me ajudar com isso
    eu preciso trabalhar hoje
    """

    with open(RAW_FILE, "w", encoding="utf-8") as f:
        f.write(sample_text)

    print("sample corpus saved")


# =========================
# 3. 清洗文本
# =========================
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d{1,2}:\d{2}(:\d{2})?", " ", text)
    text = re.sub(r"\[.*?\]|\(.*?\)", " ", text)
    text = re.sub(r"[^\w\sáàâãéêíóôõúç]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =========================
# 4. 词形还原 + 过滤
# =========================
def lemmatize(text: str):
    doc = nlp(text)

    tokens = []
    for t in doc:
        if t.is_alpha and not t.is_stop:
            lemma = t.lemma_

            if lemma not in NOISE_WORDS and len(lemma) > 2:
                tokens.append((lemma, t.pos_))

    return tokens


# =========================
# 5. 词频统计
# =========================
def build_frequency(corpus_lines):
    freq = Counter()

    for line in tqdm(corpus_lines):
        clean = clean_text(line)
        tokens = lemmatize(clean)

        for lemma, pos in tokens:
            freq[(lemma, pos)] += 1

    return freq


# =========================
# 6. 输出 Top N
# =========================
def export_top(freq, n=1000):
    sorted_words = freq.most_common(n)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for (word, pos), count in sorted_words:
            f.write(f"{word}\t{pos}\t{count}\n")

    print(f"saved top {n} words -> {OUTPUT_FILE}")


# =========================
# 7. 主流程
# =========================
def run():
    download_sample_corpus()

    with open(RAW_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    freq = build_frequency(lines)

    export_top(freq, 1000)


# =========================
# 8. 入口
# =========================
if __name__ == "__main__":
    run()