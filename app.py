import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from transformers import pipeline
from langdetect import detect
import torch
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# モデル読み込み関数（キャッシュ付き）
@st.cache_resource
def load_sentiment_models():
    """感情分析モデルを読み込む"""
    models = {}
    
    try:
        # 多言語感情分析モデル（ポジティブ/ネガティブ）
        st.info("多言語感情分析モデルを読み込み中...")
        models['multilingual'] = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
            return_all_scores=True
        )
        
        # 英語詳細感情分析モデル（6感情）
        st.info("英語詳細感情分析モデルを読み込み中...")
        models['english_emotion'] = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            return_all_scores=True
        )
        
        # 日本語感情分析モデル（代替として多言語モデルを使用）
        st.info("日本語感情分析モデルを読み込み中...")
        models['japanese_emotion'] = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
            return_all_scores=True
        )
        
        st.success("すべてのモデルの読み込みが完了しました！")
        return models
        
    except Exception as e:
        st.error(f"モデルの読み込み中にエラーが発生しました: {str(e)}")
        return None

# 言語検出関数
def detect_language(text):
    """テキストの言語を検出する"""
    try:
        detected_lang = detect(text)
        # 言語コードを日本語に変換
        lang_map = {
            'ja': '日本語',
            'en': '英語',
            'zh': '中国語',
            'ko': '韓国語',
            'es': 'スペイン語',
            'fr': 'フランス語',
            'de': 'ドイツ語'
        }
        return lang_map.get(detected_lang, detected_lang)
    except Exception:
        return "不明"

# 感情分析実行関数
def analyze_emotion(text, language_mode, models):
    """感情分析を実行する"""
    if not models:
        return None
    
    # 言語検出
    detected_lang = detect_language(text)
    
    # 使用するモデルを決定
    if language_mode == "自動検出":
        if detected_lang == "日本語":
            model_type = "japanese_emotion"
        elif detected_lang == "英語":
            model_type = "english_emotion"
        else:
            model_type = "multilingual"
    elif language_mode == "日本語":
        model_type = "japanese_emotion"
    else:  # 英語
        model_type = "english_emotion"
    
    try:
        # 感情分析実行
        results = models[model_type](text)
        
        # 結果を整理
        emotions = []
        for result in results[0]:  # Access the first element (inner list)
            emotions.append({
                'emotion': result['label'],
                'score': result['score']
            })
        
        return {
            'emotions': emotions,
            'detected_language': detected_lang,
            'model_used': model_type
        }
        
    except Exception as e:
        st.error(f"感情分析中にエラーが発生しました: {str(e)}")
        return None

# ページ設定
st.set_page_config(
    page_title="感情分析アプリ",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# タイトル
st.title("😊 感情分析アプリ")
st.markdown("---")

# サイドバー
with st.sidebar:
    st.header("⚙️ 設定")
    
    # 言語選択
    language_mode = st.radio(
        "言語モード",
        ["自動検出", "日本語", "英語"],
        help="自動検出を選択すると、入力テキストの言語を自動で判定します"
    )
    
    st.markdown("---")
    
    # モデル情報
    st.header("📊 モデル情報")
    st.info("""
    **使用モデル:**
    - 多言語感情分析
    - 英語詳細感情分析
    - 日本語詳細感情分析
    """)
    
    st.markdown("---")
    
    # アプリ情報
    st.header("ℹ️ アプリ情報")
    st.caption("""
    このアプリは学習済みモデルを使用して
    テキストの感情を分析します。
    
    対応言語: 日本語・英語
    分析感情: 喜び、悲しみ、怒り、恐れ、驚き、中立
    """)

# セッション状態の初期化
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

# モデル読み込み
with st.spinner("モデルを読み込み中..."):
    models = load_sentiment_models()

# メインエリア
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📝 テキスト入力")
    
    # テキスト入力エリア
    text_input = st.text_area(
        "分析したいテキストを入力してください",
        height=150,
        placeholder="例: 今日はとても良い天気で気分が良いです！",
        help="日本語または英語でテキストを入力してください"
    )
    
    # 分析実行ボタン
    analyze_button = st.button(
        "🔍 感情分析を実行",
        type="primary",
        use_container_width=True
    )

with col2:
    st.header("📈 分析結果")
    
    if not text_input:
        st.info("テキストを入力して分析を実行してください")
    elif not analyze_button:
        st.info("「感情分析を実行」ボタンをクリックしてください")
    else:
        # 感情分析実行
        if models:
            with st.spinner("感情分析を実行中..."):
                result = analyze_emotion(text_input, language_mode, models)
                
                if result:
                    # 結果表示
                    st.success("分析が完了しました！")
                    
                    # 検出された言語
                    st.metric("検出された言語", result['detected_language'])
                    
                    # 感情スコア表示
                    st.subheader("感情スコア")
                    
                    # 最も高いスコアの感情を特定
                    dominant_emotion = max(result['emotions'], key=lambda x: x['score'])
                    
                    # 主要感情をハイライト表示
                    col_emotion, col_score = st.columns([2, 1])
                    with col_emotion:
                        st.metric("主要感情", dominant_emotion['emotion'])
                    with col_score:
                        st.metric("信頼度", f"{dominant_emotion['score']:.1%}")
                    
                    # 全感情のスコア表示
                    st.subheader("全感情スコア")
                    
                    # 感情の日本語化マップ
                    emotion_map = {
                        'LABEL_0': 'ネガティブ',
                        'LABEL_1': 'ポジティブ',
                        'joy': '喜び',
                        'sadness': '悲しみ',
                        'anger': '怒り',
                        'fear': '恐れ',
                        'surprise': '驚き',
                        'neutral': '中立'
                    }
                    
                    # データフレーム作成
                    emotion_data = []
                    for emotion_item in result['emotions']:
                        emotion = emotion_item['emotion']
                        score = emotion_item['score']
                        japanese_emotion = emotion_map.get(emotion, emotion)
                        emotion_data.append({
                            '感情': japanese_emotion,
                            'スコア': score,
                            '英語名': emotion
                        })
                    
                    df_emotions = pd.DataFrame(emotion_data)
                    df_emotions = df_emotions.sort_values('スコア', ascending=False)
                    
                    # 棒グラフで可視化
                    fig = px.bar(
                        df_emotions, 
                        x='感情', 
                        y='スコア',
                        title="感情スコア分布",
                        color='スコア',
                        color_continuous_scale='RdYlBu_r'
                    )
                    fig.update_layout(
                        xaxis_title="感情",
                        yaxis_title="スコア",
                        showlegend=False,
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 詳細スコア表示
                    st.subheader("詳細スコア")
                    for _, row in df_emotions.iterrows():
                        st.write(f"**{row['感情']}** ({row['英語名']})")
                        st.progress(row['スコア'])
                        st.caption(f"{row['スコア']:.1%}")
                        st.markdown("---")
                    
                    # 履歴に追加
                    history_item = {
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'text': text_input,
                        'language': result['detected_language'],
                        'dominant_emotion': dominant_emotion['emotion'],
                        'emotions': result['emotions']
                    }
                    st.session_state.analysis_history.append(history_item)
                    
                else:
                    st.error("感情分析に失敗しました。テキストを確認してください。")
        else:
            st.error("モデルの読み込みに失敗しました。ページを再読み込みしてください。")

# 履歴セクション
if st.session_state.analysis_history:
    st.markdown("---")
    st.header("📚 分析履歴")
    
    # 履歴クリアボタン
    col_clear, col_export = st.columns([1, 1])
    with col_clear:
        if st.button("🗑️ 履歴をクリア", type="secondary"):
            st.session_state.analysis_history = []
            st.rerun()
    
    with col_export:
        if st.button("📊 履歴をCSV出力"):
            if st.session_state.analysis_history:
                # 履歴をDataFrameに変換
                history_data = []
                for item in st.session_state.analysis_history:
                    history_data.append({
                        'タイムスタンプ': item['timestamp'],
                        'テキスト': item['text'],
                        '言語': item['language'],
                        '主要感情': item['dominant_emotion']
                    })
                
                df_history = pd.DataFrame(history_data)
                csv = df_history.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="CSVファイルをダウンロード",
                    data=csv,
                    file_name=f"emotion_analysis_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
    
    # 履歴表示
    for i, history_item in enumerate(reversed(st.session_state.analysis_history[-10:])):
        with st.expander(f"分析 {len(st.session_state.analysis_history) - i}: {history_item['timestamp']}"):
            col_text, col_info = st.columns([2, 1])
            
            with col_text:
                st.write(f"**テキスト:** {history_item['text']}")
            
            with col_info:
                st.write(f"**言語:** {history_item['language']}")
                st.write(f"**主要感情:** {history_item['dominant_emotion']}")
                
                # 感情スコアの簡易表示
                if 'emotions' in history_item:
                    st.write("**感情スコア:**")
                    for emotion_data in history_item['emotions'][:3]:  # 上位3つ
                        emotion = emotion_data['emotion']
                        score = emotion_data['score']
                        
                        # 感情の日本語化
                        emotion_map = {
                            'LABEL_0': 'ネガティブ',
                            'LABEL_1': 'ポジティブ',
                            'joy': '喜び',
                            'sadness': '悲しみ',
                            'anger': '怒り',
                            'fear': '恐れ',
                            'surprise': '驚き',
                            'neutral': '中立'
                        }
                        
                        japanese_emotion = emotion_map.get(emotion, emotion)
                        st.caption(f"{japanese_emotion}: {score:.1%}")
    
    # 履歴統計
    if len(st.session_state.analysis_history) > 1:
        st.subheader("📈 履歴統計")
        
        # 言語分布
        languages = [item['language'] for item in st.session_state.analysis_history]
        lang_counts = pd.Series(languages).value_counts()
        
        col_lang, col_emotion = st.columns(2)
        
        with col_lang:
            st.write("**言語分布**")
            fig_lang = px.pie(
                values=lang_counts.values,
                names=lang_counts.index,
                title="分析言語の分布"
            )
            st.plotly_chart(fig_lang, use_container_width=True)
        
        with col_emotion:
            st.write("**主要感情分布**")
            emotions = [item['dominant_emotion'] for item in st.session_state.analysis_history]
            emotion_counts = pd.Series(emotions).value_counts()
            
            fig_emotion = px.bar(
                x=emotion_counts.index,
                y=emotion_counts.values,
                title="主要感情の分布"
            )
            st.plotly_chart(fig_emotion, use_container_width=True)

# フッター
st.markdown("---")
st.caption("感情分析アプリ v1.0 | Powered by Hugging Face Transformers")
