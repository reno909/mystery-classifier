import streamlit as st
import pandas as pd
from janome.tokenizer import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import matplotlib.pyplot as plt

# --- ページ設定 ---
st.set_page_config(page_title="ミステリー・トリック分類器", layout="centered")

# --- タイトルと説明 ---
st.title("🕵️‍♂️ ミステリー・トリック分類器")
st.write("「一人二役」の犯行トリックをAIが判定します。")
st.sidebar.info("卒業論文用プロトタイプ: 江戸川乱歩『類別トリック集成』に基づく分類")

# --- 1. データの読み込みと学習（キャッシュして高速化） ---
@st.cache_resource
def load_and_train():
    df = pd.read_csv('mystery_dataset.csv', encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    
    t = Tokenizer()
    def tokenize(text):
        tokens = t.tokenize(str(text))
        return " ".join([token.base_form for token in tokens if token.part_of_speech.split(',')[0] in ['名詞', '動詞', '形容詞']])
    
    df['tokenized_text'] = df['Trick_Summary'].apply(tokenize)
    
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['tokenized_text'])
    y = df['Label']
    
    model = SVC(kernel='linear', probability=True)
    model.fit(X, y)
    return model, vectorizer, t, tokenize

model, vectorizer, t, tokenize = load_and_train()

# --- 2. ユーザー入力エリア ---
st.subheader("あらすじ（サマリー）を入力")
user_input = st.text_area("未読小説のトリックやあらすじを詳しく入力してください：", 
                          placeholder="例：犯人は被害者の親友になりすまし、変装して現場を立ち去った...", height=150)

if st.button("AI判定を開始"):
    if user_input:
        # 判定実行
        tokenized_input = tokenize(user_input)
        vec_input = vectorizer.transform([tokenized_input])
        prob = model.predict_proba(vec_input)[0][1]
        
        # 結果表示
        st.divider()
        st.subheader("判定結果")
        
        if prob > 0.5:
            st.error(f"判定： **一人二役トリックの可能性が高い**（確率: {prob*100:.1f}%）")
        else:
            st.success(f"判定： **他のトリックの可能性が高い**（一人二役である確率: {prob*100:.1f}%）")
        
        # --- 3. 判定の根拠（可視化） ---
        st.write("#### 💡 AIが注目した単語（重要度ランキング）")
        feature_names = vectorizer.get_feature_names_out()
        coefs = model.coef_.toarray()[0]
        importance_df = pd.DataFrame({'単語': feature_names, '重要度': coefs})
        top_words = importance_df.sort_values(by='重要度', ascending=False).head(10)
        
        # グラフ作成
        fig, ax = plt.subplots()
        ax.barh(top_words['単語'], top_words['重要度'], color='skyblue')
        ax.invert_yaxis()
        st.pyplot(fig)
        
        st.caption("※グラフの数値が高いほど、AIが『一人二役』だと判断する強い材料になっています。")
    else:
        st.warning("あらすじを入力してください。")