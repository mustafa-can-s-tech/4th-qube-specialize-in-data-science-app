import os
import re
from pathlib import Path
import joblib
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from huggingface_hub import snapshot_download

st.set_page_config(
    page_title="4th Qube - Specialize in Data Science",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------------------------------------
# ÖZEL CSS TASARIMI (4x2 KART DÜZENİ VE ORTALANMIŞ PROJE KARTLARI)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
/* 1. Streamlit üst araç çubuğunun yer kaplamasını önle */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0rem !important;
}

/* 2. Sayfa en üstü ile Mavi Başlık Kutusu arası (1. Kırmızı Çizgi) */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 1.5rem !important;
}

/* 4. Mavi Başlık Kutusunun kendi dış boşluklarını sıfırla */
div[data-testid="stVerticalBlock"] > div:first-child,
div[data-testid="stVerticalBlock"] > div:first-child > div {
    margin-top: 0rem !important;
    margin-bottom: 0rem !important;
}

/* 5. Divider çizgisinin üstü (2. Kırmızı Çizgi) ve altı (3. Kırmızı Çizgi) */
hr, div[data-testid="stDivider"] hr {
    margin-top: 1.5rem !important;
    margin-bottom: 1.5rem !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1.5rem 1rem;
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 20px rgba(30, 58, 138, 0.2);
    }
    .folder-card {
        width: 100%;
        box-sizing: border-box;
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.04);
        transition: all 0.2s ease-in-out;
        margin-bottom: 0 !important;
        min-height: 155px;
    }
    .folder-card:hover {
        border-color: #3b82f6;
        transform: translateY(-3px);
        box-shadow: 0 8px 18px rgba(59, 130, 246, 0.15);
    }
    .folder-icon {
        font-size: 2.3rem;
        margin-bottom: 0.4rem;
    }
    .folder-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.3rem;
    }
    .folder-desc {
        font-size: 0.85rem;
        color: #475569;
    }
    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 600;
    }

    /* Streamlit buton kapsayıcılarını ve butonları tam genişliğe yay */
    div[data-testid="stButton"],
    div[data-testid="stButton"] > button,
    .stButton,
    .stButton > button {
        width: 100% !important;
        max-width: 100% !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        box-sizing: border-box !important;
    }

    /* Kartın bulunduğu element ile hemen sonraki buton elementini birleştir */
    div[data-testid="stElementContainer"]:has(.folder-card),
    .element-container:has(.folder-card) {
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(.folder-card) + div[data-testid="stElementContainer"],
    .element-container:has(.folder-card) + .element-container {
        margin-top: -1rem !important;
        padding-top: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(.folder-card) + div[data-testid="stElementContainer"] .stButton > button,
    .element-container:has(.folder-card) + .element-container .stButton > button {
        width: 100% !important;
        max-width: 100% !important;
        margin-top: 0 !important;
        border-radius: 0 0 14px 14px !important;
        border: 1px solid #e2e8f0 !important;
        border-top: 1px solid #e2e8f0 !important;
    }

    /* Ana sayfa kategori kartları: açıklamalar tamamen görünür, kart + buton tek modül */
    .home-folder-card {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        width: 100% !important;
        height: auto !important;
        min-height: 175px !important;
        padding: 1.25rem 1rem 1rem 1rem !important;
        box-sizing: border-box !important;
        margin-bottom: 0 !important;
        border-radius: 14px 14px 0 0 !important;
        border: 1.5px solid #e2e8f0 !important;
        border-bottom: none !important;
        transition: all 0.2s ease-in-out !important;
    }
    /* Tek başına kart hover hareketi yok; hareketi kapsayıcı kolon birlikte yönetir. */
    .home-folder-card:hover {
        transform: none !important;
    }

    /* Ana sayfa kolonunda kart ve buton arasındaki varsayılan Streamlit boşluğunu kaldır */
    div[data-testid="stColumn"]:has(.home-folder-card) > div[data-testid="stVerticalBlock"],
    div[data-testid="column"]:has(.home-folder-card) > div[data-testid="stVerticalBlock"] {
        gap: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(.home-folder-card),
    .element-container:has(.home-folder-card) {
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(.home-folder-card) + div[data-testid="stElementContainer"],
    .element-container:has(.home-folder-card) + .element-container {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }

    /* Yalnızca ana sayfa kategori kartlarının altındaki butonun ölçü ve görünümü */
    div[data-testid="stColumn"]:has(.home-folder-card) .stButton,
    div[data-testid="column"]:has(.home-folder-card) .stButton {
        width: 100% !important;
        max-width: 100% !important;
        margin-top: 0 !important;
    }
    div[data-testid="stColumn"]:has(.home-folder-card) .stButton > button,
    div[data-testid="column"]:has(.home-folder-card) .stButton > button {
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        margin-top: 0 !important;
        border-radius: 0 0 14px 14px !important;
        border: 1.5px solid #e2e8f0 !important;
        border-top: 1px solid #e2e8f0 !important;
        background-color: #f1f5f9 !important;
        color: #0f172a !important;
        transition: all 0.2s ease-in-out !important;
    }

    /* Kolon hover olduğunda kart ve buton birlikte yükselir ve birlikte vurgulanır */
    div[data-testid="stColumn"]:has(.home-folder-card):hover .home-folder-card,
    div[data-testid="column"]:has(.home-folder-card):hover .home-folder-card {
        transform: translateY(-4px) !important;
        border-color: #3b82f6 !important;
        box-shadow: 0 8px 18px rgba(59, 130, 246, 0.15) !important;
    }
    div[data-testid="stColumn"]:has(.home-folder-card):hover .stButton > button,
    div[data-testid="column"]:has(.home-folder-card):hover .stButton > button {
        transform: translateY(-4px) !important;
        border-color: #3b82f6 !important;
        background-color: #2563eb !important;
        color: #ffffff !important;
    }

    /* Streamlit başlıklarının yanında beliren anchor ikonlarını gizle */
    [data-testid="stHeaderActionElements"],
    [data-testid="stHeadingWithActionElements"] a,
    .stMarkdown a[href^="#"],
    h1 a, h2 a, h3 a, h4 a, h5 a, h6 a {
        display: none !important;
        visibility: hidden !important;
    }

    /* Footer: sade tek satır ve eşit üst-alt boşluk */
    .site-footer-container {
        display: flex;
        justify-content: center;
        align-items: center;
        width: 100%;
        margin: 0;
        padding: 24px 0;
    }
    .site-footer {
        display: flex;
        flex-direction: row;
        flex-wrap: nowrap;
        justify-content: center;
        align-items: center;
        gap: 12px;
        margin: 0;
        padding: 0;
        background: transparent;
        border: 0;
        border-radius: 0;
        box-shadow: none;
        text-align: center;
        line-height: 1.5;
        white-space: nowrap;
    }
    .footer-copyright {
        color: #8b949e;
        font-size: 13px;
        font-weight: 400;
    }
    .footer-separator {
        color: #8b949e;
        font-size: 14px;
        font-weight: 400;
    }
    .github-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 9999px;
        background-color: #161b22;
        color: #f0f6fc !important;
        font-weight: 500;
        font-size: 13px;
        text-decoration: none !important;
        transition: background-color 0.2s ease, border-color 0.2s ease;
    }
    .github-badge:hover {
        background-color: #202832;
        border-color: rgba(255, 255, 255, 0.28);
    }
    .github-badge svg {
        display: block;
        width: 16px;
        height: 16px;
        fill: #ffffff;
        flex-shrink: 0;
    }

    /* Footer sonrasında fazladan kaydırma alanı bırakma */
    .block-container {
        padding-bottom: 0 !important;
        margin-bottom: 0 !important;
    }
    .stMarkdown:has(.site-footer-container),
    .element-container:has(.site-footer-container) {
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
    }
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* Kategori navigasyon satırının üst ve alt iç boşluklarını eşitle */
.st-key-category-navigation {
    margin: 0 !important;
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}

/* Kategori sayfası üst navigasyonu: buton ve başlığı aynı eksende ortala */
.st-key-category-navigation [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    margin: 0 !important;
    padding: 0 !important;
}
.st-key-category-navigation [data-testid="stColumn"],
.st-key-category-navigation [data-testid="column"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Navigasyon satırındaki buton ve başlık kapsayıcılarının gizli boşluklarını kaldır */
.st-key-category-navigation [data-testid="stButton"],
.st-key-category-navigation [data-testid="stMarkdownContainer"] {
    margin: 0 !important;
    padding: 0 !important;
}
.category-page-title {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.3 !important;
}
.st-key-category_back_button button {
    min-height: 42px !important;
    padding: 0.55rem 0.9rem !important;
    border: 1px solid rgba(148, 163, 184, 0.35) !important;
    border-radius: 10px !important;
    background: #161b22 !important;
    color: #e5e7eb !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.st-key-category_back_button button:hover {
    background: #263449 !important;
    border-color: #3b82f6 !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}

/* Proje kartları: kart ve çalıştır butonu tek bir modül olarak davranır */
.project-folder-card {
    width: 100% !important;
    box-sizing: border-box !important;
    border: 1.5px solid #e2e8f0 !important;
    border-bottom: none !important;
    border-radius: 14px 14px 0 0 !important;
    margin-bottom: 0 !important;
    transition: all 0.2s ease-in-out !important;
}
.project-folder-card:hover {
    transform: none !important;
}
div[data-testid="stColumn"]:has(.project-folder-card) > div[data-testid="stVerticalBlock"],
div[data-testid="column"]:has(.project-folder-card) > div[data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
div[data-testid="stElementContainer"]:has(.project-folder-card),
.element-container:has(.project-folder-card) {
    margin-bottom: 0 !important;
    padding-bottom: 0 !important;
}
div[data-testid="stElementContainer"]:has(.project-folder-card) + div[data-testid="stElementContainer"],
.element-container:has(.project-folder-card) + .element-container {
    margin-top: 0 !important;
    padding-top: 0 !important;
}
div[data-testid="stColumn"]:has(.project-folder-card) .stButton,
div[data-testid="column"]:has(.project-folder-card) .stButton {
    width: 100% !important;
    max-width: 100% !important;
    margin-top: 0 !important;
}
div[data-testid="stColumn"]:has(.project-folder-card) .stButton > button,
div[data-testid="column"]:has(.project-folder-card) .stButton > button {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    margin-top: 0 !important;
    border: 1.5px solid #e2e8f0 !important;
    border-top: 1px solid #e2e8f0 !important;
    border-radius: 0 0 14px 14px !important;
    background: #f1f5f9 !important;
    color: #0f172a !important;
    font-weight: 600 !important;
    transition: all 0.2s ease-in-out !important;
}
/* Hover ve focus-within durumunda kart ile buton birlikte hareket eder. */
div[data-testid="stColumn"]:has(.project-folder-card):hover .project-folder-card,
div[data-testid="column"]:has(.project-folder-card):hover .project-folder-card,
div[data-testid="stColumn"]:has(.project-folder-card):focus-within .project-folder-card,
div[data-testid="column"]:has(.project-folder-card):focus-within .project-folder-card {
    transform: translateY(-4px) !important;
    border-color: #3b82f6 !important;
    box-shadow: 0 8px 18px rgba(59, 130, 246, 0.15) !important;
}
div[data-testid="stColumn"]:has(.project-folder-card):hover .stButton > button,
div[data-testid="column"]:has(.project-folder-card):hover .stButton > button,
div[data-testid="stColumn"]:has(.project-folder-card):focus-within .stButton > button,
div[data-testid="column"]:has(.project-folder-card):focus-within .stButton > button {
    transform: translateY(-4px) !important;
    border-color: #3b82f6 !important;
    background: #2563eb !important;
    color: #ffffff !important;
}
div[data-testid="stColumn"]:has(.project-folder-card) .stButton > button:active,
div[data-testid="column"]:has(.project-folder-card) .stButton > button:active {
    background: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}

/* Proje çalışma alanı: form kontrolleri için ortak, modern bölüm */
.st-key-project-workspace {
    width: 100% !important;
    box-sizing: border-box !important;
    padding: 1.25rem !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 16px !important;
    background: rgba(255, 255, 255, 0.025) !important;
}
.st-key-project-workspace [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
    column-gap: 1rem !important;
}
.st-key-project-workspace [data-testid="stColumn"] {
    min-width: 0 !important;
}
.st-key-project-workspace [data-testid="stWidgetLabel"] {
    font-weight: 600 !important;
}
.st-key-project-workspace input,
.st-key-project-workspace textarea,
.st-key-project-workspace [data-baseweb="select"] > div {
    border-radius: 10px !important;
}
.st-key-project-workspace [data-testid="stSlider"] {
    padding: 0.25rem 0.15rem !important;
}
/* Kolonlardaki form alanlarını dengeli, hafif çerçeveli gruplar halinde göster. */
.st-key-project-workspace [data-testid="stColumn"]:has([data-testid="stNumberInput"]),
.st-key-project-workspace [data-testid="stColumn"]:has([data-testid="stSlider"]),
.st-key-project-workspace [data-testid="stColumn"]:has([data-testid="stSelectbox"]),
.st-key-project-workspace [data-testid="stColumn"]:has([data-testid="stTextInput"]),
.st-key-project-workspace [data-testid="stColumn"]:has([data-testid="stTextArea"]) {
    align-self: stretch !important;
    box-sizing: border-box !important;
    padding: 0.7rem 0.85rem !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
    background: rgba(255, 255, 255, 0.02) !important;
}
.st-key-project-workspace div[data-testid="stButton"] {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
}
.st-key-project-workspace .stButton > button[data-testid="stBaseButton-primary"],
.st-key-project-workspace .stButton > button[kind="primary"] {
    width: 100% !important;
    max-width: 420px !important;
    min-height: 46px !important;
    margin: 0.85rem auto 0 !important;
    padding: 0.65rem 1.5rem !important;
    border: none !important;
    border-radius: 10px !important;
    background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%) !important;
    color: #ffffff !important;
    font-size: 1rem !important;
    font-weight: 650 !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.18) !important;
}
.st-key-project-workspace .stButton > button[data-testid="stBaseButton-primary"]:hover,
.st-key-project-workspace .stButton > button[kind="primary"]:hover {
    filter: brightness(1.08) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.28) !important;
}
.st-key-project-workspace .stButton > button[data-testid="stBaseButton-primary"]:focus-visible,
.st-key-project-workspace .stButton > button[kind="primary"]:focus-visible {
    outline: 2px solid rgba(96, 165, 250, 0.8) !important;
    outline-offset: 3px !important;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# PROJE HİYERARŞİSİ VE META BİLGİLERİ
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

CATEGORIES = [
    {
        "name": "Regression",
        "icon": "📈",
        "desc": "Sürekli sayısal hedef tahmini ve fiyat optimizasyon modelleri (3 Proje)",
        "projects": [
            {
                "name": "Real Estate Price Prediction",
                "icon": "🏠",
                "desc": "Konut yaşı, metro istasyonuna uzaklık, market sayısı ve koordinatlara göre birim alan fiyat tahmini."
            },
            {
                "name": "Price Elasticity of Demand Analysis",
                "icon": "📊",
                "desc": "Fiyat, indirim, rakip fiyatı ve pazarlama etkilerine göre talep miktarı ve fiyat esnekliği tahmini."
            },
            {
                "name": "Price Optimization",
                "icon": "💰",
                "desc": "Satış hacmi, kargo ücreti, ürün puanı ve rakip fiyatlarına göre optimum birim satış fiyatı tahmini."
            }
        ]
    },
    {
        "name": "Classification",
        "icon": "🎯",
        "desc": "İkili ve çok sınıflı makine öğrenmesi sınıflandırma modelleri (3 Proje)",
        "projects": [
            {
                "name": "Loan Approval Prediction",
                "icon": "🏦",
                "desc": "Gelir, kredi tutarı, CIBIL kredi skoru ve varlık değerlerine göre kredi onay durumu tahmini."
            },
            {
                "name": "Car Insurance Modelling",
                "icon": "🚗",
                "desc": "Sürücü yaşı, deneyimi, geçmiş kazalar ve araç yaşına göre 5 kademeli sigorta risk sınıflandırması."
            },
            {
                "name": "Compare Multiple ML Models",
                "icon": "⚖️",
                "desc": "Demografik ve finansal özelliklere göre yıllık gelir düzeyini (>50K / <=50K) tahmin eden model."
            }
        ]
    },
    {
        "name": "Clustering",
        "icon": "🧩",
        "desc": "Gözetimsiz öğrenme ile müşteri ve konum segmentasyonu (3 Proje)",
        "projects": [
            {
                "name": "User Profiling & Segmentation",
                "icon": "👥",
                "desc": "Kredi kartı bakiye, alışveriş ve nakit avans alışkanlıklarına göre kullanıcı segmentasyonu."
            },
            {
                "name": "Geospatial Clustering",
                "icon": "🗺️",
                "desc": "Enlem, boylam, fiyat ve doluluk oranına göre New York City coğrafi konum kümeleme analizi."
            },
            {
                "name": "Credit Scoring & Segmentation",
                "icon": "💳",
                "desc": "Hesap bakiyesi, kredi tutarı ve vadeye göre kredi skoru (300-850) ve müşteri segmentasyonu."
            }
        ]
    },
    {
        "name": "Data Visualization",
        "icon": "👁️",
        "desc": "Çok boyutlu keşifsel analiz ve etkileşimli gösterge panelleri (3 Proje)",
        "projects": [
            {
                "name": "Analyzing Screen Time",
                "icon": "📱",
                "desc": "Günlük ekran süresi, uygulama kategorileri, bildirim ve uyku/ruh sağlığı etkisi görselleştirmeleri."
            },
            {
                "name": "Netflix Content Strategy Analysis",
                "icon": "🎬",
                "desc": "Netflix film/dizi oranları, ülke bazlı üretim stratejileri ve yıllara göre katalog büyüme analizi."
            },
            {
                "name": "Build An Analytics Dashboard",
                "icon": "📋",
                "desc": "Perakende satış, net kâr, kâr marjı, kategori ve bölgesel performans yönetici gösterge paneli."
            }
        ]
    },
    {
        "name": "NLP",
        "icon": "💬",
        "desc": "Doğal dil işleme, duygu analizi ve müşteri destek sohbet robotu (3 Proje)",
        "projects": [
            {
                "name": "App Reviews Sentiment Analysis",
                "icon": "⭐",
                "desc": "Mobil uygulama yorumlarının Olumlu, Nötr ve Olumsuz olarak duygu sınıfı tahmini."
            },
            {
                "name": "ChatGPT Reviews Analysis",
                "icon": "✨",
                "desc": "ChatGPT kullanıcı yorumlarının metin analizi ve duygu durumu sınıflandırması."
            },
            {
                "name": "End to End Chatbot",
                "icon": "🎧",
                "desc": "Çok markalı müşteri destek verisiyle eğitilmiş bilgi getirme (Retrieval-Based) destek asistanı."
            }
        ]
    },
    {
        "name": "Time Series",
        "icon": "⏳",
        "desc": "Zaman serisi tahminleme ve finansal anomali tespiti (3 Proje)",
        "projects": [
            {
                "name": "Netflix Subscriptions Forecasting",
                "icon": "📅",
                "desc": "Haftalık kümülatif abone artışı analizi ve gelecek dönem abone projeksiyonu."
            },
            {
                "name": "Instagram Reach Analysis & Forecasting",
                "icon": "📸",
                "desc": "Medya türü ve trafik kaynağı analizi ile gelecek dönem haftalık erişim tahmini."
            },
            {
                "name": "Stock Market Anomaly Detection",
                "icon": "📈",
                "desc": "Borsa fiyat, hacim ve teknik göstergeler üzerinden olağandışı anomali günleri tespiti."
            }
        ]
    },
    {
        "name": "Deep Learning",
        "icon": "🧠",
        "desc": "Derin sinir ağları (LSTM) ve Hugging Face Transformers modelleri (2 Proje)",
        "projects": [
            {
                "name": "Text Classification Pipeline with Hugging Face Transformers",
                "icon": "📰",
                "desc": "DistilBERT mimarisi ile haber metinlerini Dünya, Spor, İş ve Bilim/Teknoloji olarak sınıflandırma."
            },
            {
                "name": "Next Word Prediction Model",
                "icon": "✍️",
                "desc": "Çift katmanlı LSTM derin öğrenme ağı ile girilen ifadeden sonraki en olası kelimeleri tahmin etme."
            }
        ]
    },
    {
        "name": "Recommendation Systems",
        "icon": "🎬",
        "desc": "İçerik benzerliği ve ağırlıklı kalite tabanlı hibrit tavsiye motoru (1 Proje)",
        "projects": [
            {
                "name": "Hybrid Recommendation System",
                "icon": "🍿",
                "desc": "TF-IDF içerik benzerliği ile Bayesian ağırlıklı kalite/popülerlik puanını birleştiren film öneri sistemi."
            }
        ]
    }
]

from huggingface_hub import snapshot_download

# Hugging Face Model Hub Depo Adın
HF_REPO_ID = "mustafa-can-s-tech/4th-qube-specialize-in-data-science"

@st.cache_resource
def sync_models_from_hf():
    """
    Yerel bilgisayarda .pkl model dosyaları varsa oradan okur;
    Streamlit Cloud üzerinde (sadece .ipynb varsa) Hugging Face Hub'dan indirir.
    """
    local_models = list((BASE_DIR / "Regression").rglob("*.pkl")) if (BASE_DIR / "Regression").exists() else []
    if len(local_models) > 0:
        return BASE_DIR

    downloaded_path = snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="model"
    )
    return Path(downloaded_path)

ACTIVE_ROOT_DIR = sync_models_from_hf()

# -----------------------------------------------------------------------------
# SESSION STATE YÖNETİMİ
# -----------------------------------------------------------------------------
if "selected_category" not in st.session_state:
    st.session_state.selected_category = None
if "selected_project" not in st.session_state:
    st.session_state.selected_project = None

def go_home():
    st.session_state.selected_category = None
    st.session_state.selected_project = None

def select_category(cat_name):
    st.session_state.selected_category = cat_name
    st.session_state.selected_project = None

def select_project(proj_name):
    st.session_state.selected_project = proj_name

# -----------------------------------------------------------------------------
# OTOMATİK MODEL VE DOSYA TARAMA YARDIMCI FONKSİYONLARI
# -----------------------------------------------------------------------------
def get_project_dir(category_name, project_name):
    direct_path = ACTIVE_ROOT_DIR / category_name / project_name
    if direct_path.exists():
        return direct_path
    if ACTIVE_ROOT_DIR.exists():
        for cat_dir in ACTIVE_ROOT_DIR.iterdir():
            if cat_dir.is_dir() and cat_dir.name.lower() == category_name.lower():
                for proj_dir in cat_dir.iterdir():
                    if proj_dir.is_dir() and proj_dir.name.lower() == project_name.lower():
                        return proj_dir
    return direct_path

def safe_load_joblib(filepath):
    try:
        return joblib.load(filepath)
    except Exception:
        try:
            with open(filepath, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            st.warning(f"⚠️ `{filepath.name}` yüklenirken sürüm uyuşmazlığı oluştu: {e}")
            return None


@st.cache_resource
def discover_and_load_artifacts(category_name, project_name):
    """
    İlgili proje klasörünü otomatik tarayarak .pkl, .keras, .h5 ve Hugging Face
    klasörlerini tespit eder ve yükler.
    """
    proj_dir = get_project_dir(category_name, project_name)
    artifacts = {
        "dir": proj_dir,
        "exists": proj_dir.exists(),
        "model": None,
        "scaler": None,
        "features": None,
        "dict_bundle": None,
        "keras_model": None,
        "hf_dir": None,
        "all_files": []
    }

    if not proj_dir.exists():
        return artifacts

    for item in sorted(proj_dir.iterdir()):
        artifacts["all_files"].append(item.name)

        # Hugging Face Transformers kayıt klasörü kontrolü
        if item.is_dir() and ((item / "config.json").exists() or (item / "tokenizer_config.json").exists()):
            artifacts["hf_dir"] = str(item)

        # Keras / TensorFlow model dosyası
        elif item.suffix in [".keras", ".h5"]:
            try:
                import tensorflow as tf
                artifacts["keras_model"] = tf.keras.models.load_model(str(item))
            except Exception as e:
                artifacts["keras_error"] = str(e)

        # Joblib / Pickle dosyaları
        elif item.suffix in [".pkl", ".joblib"]:
            fname_lower = item.name.lower()
            loaded_obj = safe_load_joblib(item)
            if loaded_obj is None: continue

            if "feature" in fname_lower or "col" in fname_lower:
                artifacts["features"] = loaded_obj
            elif "scaler" in fname_lower:
                artifacts["scaler"] = loaded_obj
            elif isinstance(loaded_obj, dict):
                artifacts["dict_bundle"] = loaded_obj
                if "model" in loaded_obj and artifacts["model"] is None:
                    artifacts["model"] = loaded_obj["model"]
                if "scaler" in loaded_obj and artifacts["scaler"] is None:
                    artifacts["scaler"] = loaded_obj["scaler"]
                if "features" in loaded_obj and artifacts["features"] is None:
                    artifacts["features"] = loaded_obj["features"]
            else:
                artifacts["model"] = loaded_obj

    return artifacts

def align_features_and_predict(artifacts, input_dict, is_clustering=False):
    """
    Kullanıcı girdisini modelin beklediği sütun sırasına ve ölçekleyiciye göre
    otomatik hizalayarak tahmin üretir.
    """
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_cols = artifacts["features"]

    if feature_cols is None and hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)

    input_df = pd.DataFrame([input_dict])

    if feature_cols is not None:
        aligned_df = pd.DataFrame(0.0, index=[0], columns=feature_cols)
        for col in feature_cols:
            if col in input_df.columns:
                aligned_df[col] = input_df[col].values
            else:
                for k, v in input_dict.items():
                    if isinstance(v, str) and col.lower() == f"{k}_{v}".lower():
                        aligned_df[col] = 1.0
    else:
        aligned_df = input_df

    x_ready = scaler.transform(aligned_df) if scaler is not None else aligned_df

    if is_clustering:
        return int(model.predict(x_ready)[0])
    return model.predict(x_ready)[0]


# -----------------------------------------------------------------------------
# PROJE BAZLI ETKİLEŞİMLİ ARAYÜZLER (21 PROJE)
# -----------------------------------------------------------------------------
def render_project_workspace(category_name, project_name):
    artifacts = discover_and_load_artifacts(category_name, project_name)
    with st.container(key="project-workspace"):

        st.markdown(f"## {project_name}")
        if not artifacts["exists"]:
            st.error(f"Proje klasörü bulunamadı: `{artifacts['dir']}`")
            return

        # =========================================================================
        # 1. REGRESSION PROJELERİ
        # =========================================================================
        if project_name == "Real Estate Price Prediction":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş model (.pkl) dosyası bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                house_age = st.number_input("Konut Yaşı (Yıl)", min_value=0, max_value=100, value=12, step=1, format="%d")
                distance_to_mrt = st.number_input("Metro İstasyonuna Uzaklık (m)", min_value=0, max_value=10000, value=450, step=50, format="%d")
                transaction_month = st.slider("İşlem Ayı", min_value=1, max_value=12, value=6, step=1, format="%d")
            with c2:
                convenience_stores = st.slider("Çevredeki Market Sayısı", min_value=0, max_value=15, value=5, step=1, format="%d")
                transaction_year = st.selectbox("İşlem Yılı", [2012, 2013], index=1)
            with c3:
                latitude = st.number_input("Enlem (Latitude)", min_value=24.90, max_value=25.05, value=24.97, step=0.00001, format="%.5f")
                longitude = st.number_input("Boylam (Longitude)", min_value=121.45, max_value=121.60, value=121.54, step=0.00001, format="%.5f")

            if st.button("Konut Fiyatını Tahmin Et", type="primary", use_container_width=True):
                center_lat, center_lon = 24.9690, 121.5334
                dist_center = float(np.sqrt((latitude - center_lat) ** 2 + (longitude - center_lon) ** 2))
                input_data = {
                    "transaction_date": transaction_year + (transaction_month / 12.0),
                    "house_age": house_age,
                    "distance_to_mrt": distance_to_mrt,
                    "convenience_stores": convenience_stores,
                    "latitude": latitude,
                    "longitude": longitude,
                    "transaction_year": transaction_year,
                    "transaction_month": transaction_month,
                    "distance_to_center": dist_center,
                    "log_distance_to_mrt": float(np.log1p(distance_to_mrt)),
                    "is_near_mrt": 1 if distance_to_mrt < 500 else 0
                }
                pred = align_features_and_predict(artifacts, input_data)
                st.success(f"Tahmini Birim Alan Konut Fiyatı: **{pred:.2f}** (10.000 NTD / Ping)")

        elif project_name == "Price Elasticity of Demand Analysis":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş model (.pkl) dosyası bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                base_sales = st.number_input("Temel Satış (Base Sales)", min_value=0, max_value=50000, value=1200, step=10, format="%d")
                price = st.number_input("Ürün Fiyatı ($)", min_value=0.01, max_value=2000.0, value=120.0, step=0.01, format="%.2f")
                discount = st.slider("İndirim Oranı (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5, format="%.1f")
            with c2:
                competitor_price = st.number_input("Rakip Fiyatı ($)", min_value=0.01, max_value=2000.0, value=125.0, step=0.01, format="%.2f")
                marketing_effect = st.number_input("Pazarlama Etkisi Katsayısı", min_value=0.0, max_value=5.0, value=1.2, step=0.1, format="%.2f")
                seasonal_effect = st.number_input("Mevsimsel Etki Katsayısı", min_value=0.0, max_value=5.0, value=1.1, step=0.1, format="%.2f")
            with c3:
                stock_availability = st.number_input("Stok Miktarı", min_value=0, max_value=50000, value=2500, step=10, format="%d")
                price_elasticity = st.number_input("Ürün Fiyat Esnekliği (PED)", min_value=-5.0, max_value=0.0, value=-1.35, step=0.01, format="%.2f")
                public_holiday = st.selectbox("Resmi Tatil Günü mü?", [0, 1], format_func=lambda x: "Evet" if x == 1 else "Hayır")

            if st.button("Talep Miktarını Tahmin Et", type="primary", use_container_width=True):
                effective_price = price * (1 - discount / 100.0)
                input_data = {
                    "Base_Sales": base_sales,
                    "Marketing_Effect": marketing_effect,
                    "Seasonal_Effect": seasonal_effect,
                    "Price": price,
                    "Discount": discount,
                    "Competitor_Price": competitor_price,
                    "Stock_Availability": stock_availability,
                    "Public_Holiday": public_holiday,
                    "Price_Elasticity": price_elasticity,
                    "Year": 2024,
                    "Month": 6,
                    "DayOfWeek": 3,
                    "Effective_Price": effective_price,
                    "Price_Diff_Competitor": effective_price - competitor_price,
                    "Price_Ratio_Competitor": effective_price / max(competitor_price, 0.1)
                }
                pred = align_features_and_predict(artifacts, input_data)
                st.success(f"Tahmini Talep Miktarı (Demand): **{int(round(pred)):,} adet**")

        elif project_name == "Price Optimization":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş model (.pkl) dosyası bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                qty = st.number_input("Satış Adedi (Qty)", min_value=1, max_value=500, value=15, step=1, format="%d")
                freight_price = st.number_input("Kargo Ücreti ($)", min_value=0.0, max_value=200.0, value=18.5, step=0.01, format="%.2f")
                product_score = st.slider("Ürün Puanı (1 - 5)", min_value=1.0, max_value=5.0, value=4.3, step=0.1, format="%.1f")
            with c2:
                lag_price = st.number_input("Önceki Dönem Fiyatı ($)", min_value=0.01, max_value=1000.0, value=89.9, step=0.01, format="%.2f")
                comp_1 = st.number_input("Rakip 1 Fiyatı ($)", min_value=0.01, max_value=1000.0, value=88.0, step=0.01, format="%.2f")
                comp_2 = st.number_input("Rakip 2 Fiyatı ($)", min_value=0.01, max_value=1000.0, value=92.0, step=0.01, format="%.2f")
            with c3:
                comp_3 = st.number_input("Rakip 3 Fiyatı ($)", min_value=0.01, max_value=1000.0, value=90.0, step=0.01, format="%.2f")
                customers = st.number_input("Müşteri Sayısı", min_value=1, max_value=1000, value=45, step=1, format="%d")
                volume = st.number_input("Ürün Hacmi", min_value=0, max_value=50000, value=3500, step=10, format="%d")

            if st.button("Optimum Birim Fiyatı Hesapla", type="primary", use_container_width=True):
                mean_comp = (comp_1 + comp_2 + comp_3) / 3.0
                input_data = {
                    "qty": qty,
                    "freight_price": freight_price,
                    "product_score": product_score,
                    "comp_1": comp_1,
                    "comp_2": comp_2,
                    "comp_3": comp_3,
                    "ps1": 4.2,
                    "ps2": 4.1,
                    "ps3": 4.3,
                    "fp1": 16.0,
                    "fp2": 17.0,
                    "fp3": 16.5,
                    "lag_price": lag_price,
                    "customers": customers,
                    "volume": volume,
                    "weekday": 20,
                    "weekend": 8,
                    "mean_comp_price": mean_comp,
                    "min_comp_price": min(comp_1, comp_2, comp_3),
                    "max_comp_price": max(comp_1, comp_2, comp_3),
                    "mean_comp_score": 4.2,
                    "score_diff_from_comp": product_score - 4.2,
                    "mean_comp_freight": 16.5,
                    "freight_diff_from_comp": freight_price - 16.5,
                    "lag_price_to_comp_ratio": lag_price / max(mean_comp, 0.1),
                    "weekend_ratio": 8.0 / 28.0
                }
                pred = align_features_and_predict(artifacts, input_data)
                st.success(f"Önerilen Optimum Birim Fiyat (Unit Price): **${pred:.2f}**")

        # =========================================================================
        # 2. CLASSIFICATION PROJELERİ
        # =========================================================================
        elif project_name == "Loan Approval Prediction":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş model (.pkl) dosyası bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                no_of_dependents = st.slider("Bakmakla Yükümlü Kişi Sayısı", min_value=0, max_value=5, value=2, step=1, format="%d")
                education = st.selectbox("Eğitim Durumu", ["Graduate", "Not Graduate"])
                self_employed = st.selectbox("Serbest Meslek mi?", ["No", "Yes"])
                income_annum = st.number_input("Yıllık Gelir", min_value=0, max_value=10000000, value=4500000, step=100000, format="%d")
            with c2:
                loan_amount = st.number_input("Talep Edilen Kredi Tutarı", min_value=0, max_value=40000000, value=12000000, step=500000, format="%d")
                loan_term = st.slider("Kredi Vadesi (Yıl)", min_value=1, max_value=20, value=10, step=1, format="%d")
                cibil_score = st.slider("CIBIL Kredi Skoru (300 - 900)", min_value=300, max_value=900, value=720, step=1, format="%d")
                bank_assets = st.number_input("Banka Mevduat Değeri", min_value=0, max_value=15000000, value=3000000, step=500000, format="%d")
            with c3:
                res_assets = st.number_input("Konut Varlık Değeri", min_value=0, max_value=30000000, value=5000000, step=500000, format="%d")
                com_assets = st.number_input("Ticari Varlık Değeri", min_value=0, max_value=20000000, value=2000000, step=500000, format="%d")
                lux_assets = st.number_input("Lüks Varlık Değeri", min_value=0, max_value=40000000, value=8000000, step=500000, format="%d")

            if st.button("Kredi Başvurusunu Değerlendir", type="primary", use_container_width=True):
                total_assets = res_assets + com_assets + lux_assets + bank_assets
                input_data = {
                    "no_of_dependents": no_of_dependents,
                    "income_annum": income_annum,
                    "loan_amount": loan_amount,
                    "loan_term": loan_term,
                    "cibil_score": cibil_score,
                    "residential_assets_value": res_assets,
                    "commercial_assets_value": com_assets,
                    "luxury_assets_value": lux_assets,
                    "bank_asset_value": bank_assets,
                    "total_assets": total_assets,
                    "loan_to_income_ratio": loan_amount / (income_annum + 1),
                    "assets_to_loan_ratio": total_assets / (loan_amount + 1),
                    "monthly_installment_est": loan_amount / (loan_term * 12),
                    "education_Not Graduate": 1 if education == "Not Graduate" else 0,
                    "self_employed_Yes": 1 if self_employed == "Yes" else 0
                }
                pred = align_features_and_predict(artifacts, input_data)
                if int(pred) == 1:
                    st.success("✅ Kredi Başvurusu Sonucu: **ONAYLANDI (Approved)**")
                else:
                    st.error("❌ Kredi Başvurusu Sonucu: **REDDEDİLDİ (Rejected)**")

        elif project_name == "Car Insurance Modelling":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş model (.pkl) dosyası bulunamadı.")
                return

            c1, c2 = st.columns(2)
            with c1:
                driver_age = st.slider("Sürücü Yaşı", min_value=18, max_value=85, value=35, step=1, format="%d")
                driver_exp = st.slider("Sürüş Deneyimi (Yıl)", min_value=0, max_value=65, value=10, step=1, format="%d")
                prev_accidents = st.slider("Geçmiş Kaza Sayısı", min_value=0, max_value=10, value=1, step=1, format="%d")
            with c2:
                annual_mileage = st.number_input("Yıllık Kilometre (x1000 km)", min_value=0, max_value=100, value=15, step=1, format="%d")
                car_year = st.slider("Araç Üretim Yılı", min_value=1950, max_value=2026, value=2018, step=1, format="%d")
                car_age = max(0, 2026 - car_year)

            if st.button("Sigorta Risk Sınıfını Tahmin Et", type="primary", use_container_width=True):
                input_data = {
                    "Driver Age": driver_age,
                    "Driver Experience": driver_exp,
                    "Previous Accidents": prev_accidents,
                    "Annual Mileage (x1000 km)": annual_mileage,
                    "Car Manufacturing Year": car_year,
                    "Car Age": car_age,
                    "Experience_Ratio": driver_exp / max(driver_age, 1),
                    "Accidents_Per_Experience": prev_accidents / (driver_exp + 1),
                    "Total_Estimated_Mileage": annual_mileage * (car_age + 1),
                    "Accidents_Per_Mileage": prev_accidents / max(annual_mileage, 1),
                    "Age_Minus_Experience": driver_age - driver_exp
                }
                pred = int(align_features_and_predict(artifacts, input_data))
                risk_names = {
                    0: "1 - ÇOK DÜŞÜK RİSK 🟢",
                    1: "2 - DÜŞÜK RİSK 🟡",
                    2: "3 - ORTA RİSK 🟠",
                    3: "4 - YÜKSEK RİSK 🔴",
                    4: "5 - ÇOK YÜKSEK RİSK 🚨"
                }
                st.info(f"Tahmin Edilen Sigorta Risk Kategorisi: **{risk_names.get(pred, str(pred))}**")

        elif project_name == "Compare Multiple ML Models":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş model (.pkl) dosyası bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.slider("Yaş (Age)", min_value=18, max_value=80, value=38, step=1, format="%d")
                edu_num = st.slider("Eğitim Yılı Kodu (Education Num)", min_value=1, max_value=16, value=13, step=1, format="%d")
                hours_per_week = st.slider("Haftalık Çalışma Saati", min_value=1, max_value=80, value=45, step=1, format="%d")
            with c2:
                capital_gain = st.number_input("Sermaye Kazancı (Capital Gain)", min_value=0, max_value=100000, value=0, step=100, format="%d")
                capital_loss = st.number_input("Sermaye Kaybı (Capital Loss)", min_value=0, max_value=5000, value=0, step=50, format="%d")
                sex = st.selectbox("Cinsiyet", ["Male", "Female"])
            with c3:
                workclass = st.selectbox("Çalışma Sınıfı", ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Federal-gov"])
                marital = st.selectbox("Medeni Durum", ["Married-civ-spouse", "Never-married", "Divorced"])
                occupation = st.selectbox("Meslek", ["Exec-managerial", "Prof-specialty", "Craft-repair", "Sales", "Adm-clerical"])

            if st.button("Gelir Düzeyini Tahmin Et", type="primary", use_container_width=True):
                input_data = {
                    "age": age,
                    "education.num": edu_num,
                    "capital.gain": capital_gain,
                    "capital.loss": capital_loss,
                    "hours.per.week": hours_per_week,
                    "net_capital": capital_gain - capital_loss,
                    "has_capital_gain": 1 if capital_gain > 0 else 0,
                    "is_overtime": 1 if hours_per_week > 40 else 0,
                    "workclass": workclass,
                    "marital.status": marital,
                    "occupation": occupation,
                    "sex": sex
                }
                pred = int(align_features_and_predict(artifacts, input_data))
                if pred == 1:
                    st.success("💵 Tahmini Yıllık Gelir Sınıfı: **>50K (50.000 $ Üzeri)**")
                else:
                    st.info("💼 Tahmini Yıllık Gelir Sınıfı: **<=50K (50.000 $ ve Altı)**")

        # =========================================================================
        # 3. CLUSTERING PROJELERİ
        # =========================================================================
        elif project_name == "User Profiling & Segmentation":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş kümeleme modeli (.pkl) bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                balance = st.number_input("Kart Bakiyesi (Balance)", min_value=0.0, max_value=20000.0, value=1500.0, step=0.01, format="%.2f")
                purchases = st.number_input("Toplam Alışveriş (Purchases)", min_value=0.0, max_value=50000.0, value=1200.0, step=0.01, format="%.2f")
                oneoff = st.number_input("Peşin Alışveriş (One-Off)", min_value=0.0, max_value=40000.0, value=800.0, step=0.01, format="%.2f")
            with c2:
                installments = st.number_input("Taksitli Alışveriş", min_value=0.0, max_value=25000.0, value=400.0, step=0.01, format="%.2f")
                cash_advance = st.number_input("Nakit Avans (Cash Advance)", min_value=0.0, max_value=50000.0, value=200.0, step=0.01, format="%.2f")
                credit_limit = st.number_input("Kredi Limiti (Credit Limit)", min_value=50.0, max_value=30000.0, value=5000.0, step=0.01, format="%.2f")
            with c3:
                payments = st.number_input("Toplam Ödeme (Payments)", min_value=0.0, max_value=50000.0, value=1400.0, step=0.01, format="%.2f")
                min_payments = st.number_input("Minimum Ödeme", min_value=0.0, max_value=20000.0, value=300.0, step=0.01, format="%.2f")
                tenure = st.slider("Müşteri Süresi (Ay)", min_value=6, max_value=12, value=12, step=1, format="%d")

            if st.button("Müşteri Segmentini Belirle", type="primary", use_container_width=True):
                input_data = {
                    "BALANCE": balance,
                    "BALANCE_FREQUENCY": 0.9,
                    "PURCHASES": purchases,
                    "ONEOFF_PURCHASES": oneoff,
                    "INSTALLMENTS_PURCHASES": installments,
                    "CASH_ADVANCE": cash_advance,
                    "PURCHASES_FREQUENCY": 0.6,
                    "ONEOFF_PURCHASES_FREQUENCY": 0.3,
                    "PURCHASES_INSTALLMENTS_FREQUENCY": 0.4,
                    "CASH_ADVANCE_FREQUENCY": 0.1,
                    "CASH_ADVANCE_TRX": 2,
                    "PURCHASES_TRX": 15,
                    "CREDIT_LIMIT": credit_limit,
                    "PAYMENTS": payments,
                    "MINIMUM_PAYMENTS": min_payments,
                    "PRC_FULL_PAYMENT": 0.2,
                    "TENURE": tenure,
                    "MONTHLY_AVG_PURCHASE": purchases / tenure,
                    "MONTHLY_CASH_ADVANCE": cash_advance / tenure,
                    "LIMIT_USAGE_RATIO": balance / (credit_limit + 1),
                    "PAYMENT_TO_MIN_RATIO": payments / (min_payments + 1),
                    "ONEOFF_PURCHASE_RATIO": oneoff / (purchases + 1)
                }
                cluster_id = align_features_and_predict(artifacts, input_data, is_clustering=True)
                st.success(f"Kullanıcı Atanan Müşteri Segmenti: **Cluster {cluster_id}**")

        elif project_name == "Geospatial Clustering":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş coğrafi kümeleme modeli (.pkl) bulunamadı.")
                return

            c1, c2 = st.columns(2)
            with c1:
                lat = st.number_input("Enlem (Latitude)", min_value=40.45, max_value=40.95, value=40.7580, step=0.00001, format="%.5f")
                lon = st.number_input("Boylam (Longitude)", min_value=-74.30, max_value=-73.65, value=-73.9855, step=0.00001, format="%.5f")
            with c2:
                price = st.number_input("Gecelik Konaklama Fiyatı ($)", min_value=0.01, max_value=5000.0, value=150.0, step=0.01, format="%.2f")
                avail = st.slider("Yıllık Müsait Gün Sayısı (availability_365)", min_value=0, max_value=365, value=180, step=1, format="%d")

            if st.button("Coğrafi Konum Kümesini Bul", type="primary", use_container_width=True):
                dist_center = float(np.sqrt((lat - 40.7580) ** 2 + (lon - (-73.9855)) ** 2))
                input_data = {
                    "latitude": lat,
                    "longitude": lon,
                    "distance_to_center": dist_center,
                    "log_price": float(np.log1p(price)),
                    "occupancy_rate_est": (365 - avail) / 365.0
                }
                cluster_id = align_features_and_predict(artifacts, input_data, is_clustering=True)
                st.success(f"İlanın Ait Olduğu Coğrafi Bölge Kümesi: **Bölge Kümesi #{cluster_id}**")

        elif project_name == "Credit Scoring & Segmentation":
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş kredi segmentasyonu modeli (.pkl) bulunamadı.")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.slider("Yaş", min_value=18, max_value=85, value=34, step=1, format="%d")
                job = st.selectbox("Meslek Düzeyi (0-3)", [0, 1, 2, 3], index=2)
                housing = st.selectbox("Konut Durumu", ["own", "rent", "free"])
            with c2:
                saving = st.selectbox("Birikim Hesabı", ["none", "little", "moderate", "quite rich", "rich"], index=2)
                checking = st.selectbox("Vadesiz Hesap", ["none", "little", "moderate", "rich"], index=1)
            with c3:
                credit_amount = st.number_input("Kredi Tutarı", min_value=250, max_value=20000, value=3500, step=50, format="%d")
                duration = st.slider("Vade (Ay)", min_value=3, max_value=72, value=24, step=1, format="%d")

            if st.button("Kredi Skoru ve Segmentini Hesapla", type="primary", use_container_width=True):
                saving_map = {"none": 0, "little": 1, "moderate": 2, "quite rich": 3, "rich": 4}
                checking_map = {"none": 0, "little": 1, "moderate": 2, "rich": 3}
                housing_map = {"rent": 1, "free": 2, "own": 3}

                s_score = saving_map[saving]
                c_score = checking_map[checking]
                h_score = housing_map[housing]
                monthly_inst = credit_amount / duration

                raw_score = s_score * 25 + c_score * 25 + h_score * 20 + job * 15 + (age / 75.0) * 50 - (monthly_inst / 1500.0) * 60
                credit_score = int(np.clip(300 + ((raw_score + 50) / 300.0) * 550, 300, 850))

                input_data = {
                    "Age": age,
                    "Job": job,
                    "Credit amount": credit_amount,
                    "Duration": duration,
                    "Saving_Score": s_score,
                    "Checking_Score": c_score,
                    "Housing_Score": h_score,
                    "Monthly_Installment": monthly_inst,
                    "Log_Credit_Amount": float(np.log1p(credit_amount)),
                    "Credit_Score": credit_score
                }
                cluster_id = align_features_and_predict(artifacts, input_data, is_clustering=True)
                st.metric("Hesaplanan Kredi Skoru (300 - 850)", f"{credit_score}")
                st.success(f"Müşteri Kredi Segmenti: **Segment {cluster_id}**")

        # =========================================================================
        # 4. DATA VISUALIZATION PROJELERİ
        # =========================================================================
        elif category_name == "Data Visualization":
            bundle = artifacts["dict_bundle"]
            if bundle is None:
                st.warning("Bu klasörde özet analiz dosyası (.pkl) bulunamadı.")
                return

            if project_name == "Analyzing Screen Time":
                m1, m2, m3 = st.columns(3)
                m1.metric("Toplam Kayıt", f"{bundle.get('total_records', 0):,}")
                m2.metric("Ort. Günlük Ekran Süresi", f"{bundle.get('avg_daily_screen_time', 0):.1f} dk")
                m3.metric("En Yoğun Kategori", str(bundle.get("top_category_by_screen_time", "-")))

                if "category_summary" in bundle:
                    st.subheader("Uygulama Kategorilerine Göre Ortalama Ekran Süresi")
                    cat_df = bundle["category_summary"]
                    st.bar_chart(cat_df.set_index("app_category")["daily_screen_time_minutes"])
                    st.dataframe(cat_df, use_container_width=True)

            elif project_name == "Netflix Content Strategy Analysis":
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Toplam İçerik", f"{bundle.get('total_titles', 0):,}")
                m2.metric("Film Sayısı", f"{bundle.get('movie_count', 0):,}")
                m3.metric("Dizi Sayısı", f"{bundle.get('tv_show_count', 0):,}")
                m4.metric("Lider Ülke", str(bundle.get("top_country", "-")))

                c1, c2 = st.columns(2)
                with c1:
                    if "top_countries_df" in bundle:
                        st.subheader("En Çok İçerik Üreten İlk 10 Ülke")
                        st.bar_chart(bundle["top_countries_df"].set_index("country")["count"])
                with c2:
                    if "top_genres_df" in bundle:
                        st.subheader("En Popüler İlk 10 İçerik Kategorisi")
                        st.bar_chart(bundle["top_genres_df"].set_index("genre")["count"])

            elif project_name == "Build An Analytics Dashboard":
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Toplam Satış", f"${bundle.get('total_sales', 0):,.2f}")
                m2.metric("Toplam Net Kâr", f"${bundle.get('total_profit', 0):,.2f}")
                m3.metric("Genel Kâr Marjı", f"%{bundle.get('overall_margin_pct', 0):.2f}")
                m4.metric("Benzersiz Sipariş", f"{bundle.get('total_orders', 0):,}")

                c1, c2 = st.columns(2)
                with c1:
                    if "category_perf_df" in bundle:
                        st.subheader("Kategori Bazında Satış ve Kâr")
                        st.bar_chart(bundle["category_perf_df"].set_index("Category")[["Sales", "Profit"]])
                with c2:
                    if "subcat_perf_df" in bundle:
                        st.subheader("Alt Kategorilere Göre Kâr / Zarar")
                        st.bar_chart(bundle["subcat_perf_df"].set_index("Sub-Category")["Profit"])

        # =========================================================================
        # 5. NLP PROJELERİ
        # =========================================================================
        elif project_name in ["App Reviews Sentiment Analysis", "ChatGPT Reviews Analysis"]:
            if artifacts["model"] is None:
                st.warning("Bu klasörde kaydedilmiş NLP duygu analizi modeli (.pkl) bulunamadı.")
                return

            user_text = st.text_area(
                "Analiz Edilecek İngilizce Yorumu Girin:",
                value="This application is super helpful and fast, I use it every single day!",
                height=110
            )

            if st.button("Duygu Analizi Yap", type="primary", use_container_width=True):
                cleaned = re.sub(r"[^\w\s]", "", user_text.lower())
                cleaned = re.sub(r"\d+", "", cleaned).strip()
                pred = int(artifacts["model"].predict([cleaned])[0])
                labels = {0: "Olumsuz (Negative) 😞", 1: "Nötr (Neutral) 😐", 2: "Olumlu (Positive) 😊"}
                st.success(f"Tahmin Edilen Duygu Durumu: **{labels.get(pred, str(pred))}**")

        elif project_name == "End to End Chatbot":
            bundle = artifacts["dict_bundle"]
            if bundle is None:
                st.warning("Bu klasörde kaydedilmiş chatbot modeli (.pkl) bulunamadı.")
                return

            from sklearn.metrics.pairwise import cosine_similarity

            user_msg = st.text_input(
                "Müşteri Destek Sorunuzu Yazın (İngilizce):",
                value="My flight was delayed and I missed my connection what should I do?"
            )

            if st.button("Yanıt Al", type="primary", use_container_width=True):
                cleaned = re.sub(r"http\S+|www\S+|@\w+|[^\w\s]|\d+", " ", user_msg.lower())
                cleaned = " ".join(cleaned.split())
                vec = bundle["vectorizer"].transform([cleaned])
                sims = cosine_similarity(vec, bundle["question_vectors"]).flatten()
                best_idx = int(sims.argmax())
                best_score = float(sims[best_idx])

                if best_score < 0.25:
                    reply = "Thank you for reaching out. Could you please share a few more details so our support team can assist you?"
                else:
                    reply = bundle["answers"][best_idx]

                st.info(f"**Müşteri Destek Yanıtı** *(Benzerlik Skoru: {best_score:.2f})*:\n\n{reply}")

        # =========================================================================
        # 6. TIME SERIES PROJELERİ
        # =========================================================================
        elif project_name in ["Netflix Subscriptions Forecasting", "Instagram Reach Analysis & Forecasting"]:
            bundle = artifacts["dict_bundle"]
            if bundle is None:
                st.warning("Bu klasörde kaydedilmiş zaman serisi modeli (.pkl) bulunamadı.")
                return

            if "metrics_df" in bundle:
                st.subheader("Model Karşılaştırma Metrikleri")
                st.dataframe(bundle["metrics_df"], use_container_width=True)

            if "forecast_df" in bundle:
                st.subheader("Gelecek 12 Haftalık Tahmin Projeksiyonu")
                f_df = bundle["forecast_df"]
                st.dataframe(f_df, use_container_width=True)
                val_col = [c for c in f_df.columns if c != "Forecast_Date"][0]
                st.line_chart(f_df.set_index("Forecast_Date")[val_col])

        elif project_name == "Stock Market Anomaly Detection":
            bundle = artifacts["dict_bundle"]
            if bundle is None:
                st.warning("Bu klasörde kaydedilmiş borsa anomali modeli (.pkl) bulunamadı.")
                return

            if "comparison_df" in bundle:
                st.subheader("Anomali Tespit Algoritmaları Karşılaştırması")
                st.dataframe(bundle["comparison_df"], use_container_width=True)

            st.subheader("Canlı Günlük İşlem Anomali Kontrolü")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                p_change = st.number_input("Günlük Fiyat Değişimi", min_value=-50.0, max_value=50.0, value=12.5, step=0.1, format="%.1f")
                d_range = st.number_input("Gün İçi Fiyat Aralığı (High - Low)", min_value=0.0, max_value=100.0, value=18.0, step=0.1, format="%.1f")
            with c2:
                p_z = st.number_input("Fiyat Z-Skoru", min_value=-6.0, max_value=6.0, value=2.8, step=0.1, format="%.1f")
                c_z = st.number_input("Değişim Z-Skoru", min_value=-6.0, max_value=6.0, value=2.4, step=0.1, format="%.1f")
            with c3:
                v_z = st.number_input("Hacim Z-Skoru", min_value=-6.0, max_value=6.0, value=3.1, step=0.1, format="%.1f")
                rsi = st.slider("RSI Göstergesi", min_value=0.0, max_value=100.0, value=78.0, step=0.1, format="%.1f")
            with c4:
                macd = st.number_input("MACD", min_value=-20.0, max_value=20.0, value=4.5, step=0.01, format="%.2f")
                sentiment = st.slider("Piyasa Sentiment (-1 / +1)", min_value=-1.0, max_value=1.0, value=-0.6, step=0.01, format="%.2f")

            if st.button("Anomali Durumunu Kontrol Et", type="primary", use_container_width=True):
                row_vals = np.array([[p_change, d_range, p_z, c_z, v_z, rsi, macd, sentiment]])
                scaled_vals = bundle["scaler"].transform(row_vals)
                pred = int(bundle["model"].predict(scaled_vals)[0])
                if pred == -1:
                    st.error("🚨 **ANOMALİ TESPİT EDİLDİ!** Olağandışı fiyat/hacim hareketi.")
                else:
                    st.success("✅ **NORMAL PİYASA HAREKETİ:** Herhangi bir anomali saptanmadı.")

        # =========================================================================
        # 7. DEEP LEARNING PROJELERİ
        # =========================================================================
        elif project_name == "Text Classification Pipeline with Hugging Face Transformers":
            if artifacts["hf_dir"] is None:
                st.warning("Bu klasörde kaydedilmiş Hugging Face Transformers model klasörü bulunamadı.")
                return

            news_text = st.text_area(
                "Sınıflandırılacak İngilizce Haber Metnini Girin:",
                value="Wall Street stocks rally as Federal Reserve signals interest rate cuts later this year",
                height=100
            )

            if st.button("Haber Kategorisini Tahmin Et", type="primary", use_container_width=True):
                from transformers import pipeline
                clf = pipeline("text-classification", model=artifacts["hf_dir"], tokenizer=artifacts["hf_dir"])
                res = clf(news_text)[0]
                st.success(f"Tahmin Edilen Haber Kategorisi: **{res['label']}** (Güven Skoru: **%{res['score'] * 100:.2f}**)")

        elif project_name == "Next Word Prediction Model":
            keras_model = artifacts["keras_model"]
            bundle = artifacts["dict_bundle"]
            if keras_model is None or bundle is None:
                st.warning("Bu klasörde kaydedilmiş LSTM modeli (.keras) veya tokenizer (.pkl) bulunamadı.")
                return

            from tensorflow.keras.preprocessing.sequence import pad_sequences

            seed_text = st.text_input("Başlangıç Metnini Yazın (İngilizce):", value="machine learning is")
            top_k = st.slider("Önerilecek Kelime Sayısı", min_value=1, max_value=5, value=3, step=1, format="%d")

            if st.button("Sonraki Kelimeleri Tahmin Et", type="primary", use_container_width=True):
                cleaned = re.sub(r"[^a-z\s]", " ", seed_text.lower()).strip()
                token_list = bundle["tokenizer"].texts_to_sequences([cleaned])[0]
                padded = pad_sequences([token_list], maxlen=bundle["max_sequence_len"] - 1, padding="pre")
                probs = keras_model.predict(padded, verbose=0)[0]
                top_indices = probs.argsort()[-top_k:][::-1]
                idx_to_word = bundle["index_to_word"]

                st.subheader("En Olası Sonraki Kelime Önerileri:")
                for rank, idx in enumerate(top_indices, 1):
                    word = idx_to_word.get(int(idx), "<OOV>")
                    st.write(f"**{rank}. {word}** — Olasılık: `%{probs[idx] * 100:.2f}`")

        # =========================================================================
        # 8. RECOMMENDATION SYSTEMS PROJESİ
        # =========================================================================
        elif project_name == "Hybrid Recommendation System":
            bundle = artifacts["dict_bundle"]
            if bundle is None:
                st.warning("Bu klasörde kaydedilmiş hibrit tavsiye modeli (.pkl) bulunamadı.")
                return

            movies_df = bundle["movies_df"]
            title_to_idx = bundle["title_to_idx"]
            nn_model = bundle["nn_model"]
            tfidf_matrix = bundle["tfidf_matrix"]

            movie_list = sorted(list(title_to_idx.keys()))
            default_idx = movie_list.index("Avatar") if "Avatar" in movie_list else 0

            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                selected_movie = st.selectbox("Bir Film Seçin:", movie_list, index=default_idx)
            with c2:
                top_n = st.slider("Öneri Sayısı", min_value=5, max_value=15, value=10, step=1, format="%d")
            with c3:
                content_weight = st.slider("İçerik Benzerliği Ağırlığı", min_value=0.1, max_value=0.9, value=0.7, step=0.01, format="%.2f")

            if st.button("Hibrit Film Önerilerini Getir", type="primary", use_container_width=True):
                idx = title_to_idx[selected_movie]
                distances, indices = nn_model.kneighbors(tfidf_matrix[idx], n_neighbors=40)
                cand_indices = indices.flatten()[1:]
                sims = 1 - distances.flatten()[1:]

                candidates = movies_df.iloc[cand_indices].copy()
                candidates["Content_Similarity"] = sims
                candidates["Hybrid_Score"] = (
                    content_weight * candidates["Content_Similarity"] +
                    (1.0 - content_weight) * candidates["quality_popularity_score"]
                )
                recs = candidates.sort_values("Hybrid_Score", ascending=False).head(top_n).reset_index(drop=True)
                st.subheader(f"'{selected_movie}' İçin En İyi {top_n} Hibrit Film Önerisi")
                st.dataframe(
                    recs[["unique_title", "release_year", "vote_average", "Content_Similarity", "Hybrid_Score"]],
                    use_container_width=True
                )

# -----------------------------------------------------------------------------
# ANA SAYFA VE KATEGORİ SAYFALARI YÖNLENDİRME MİMARİSİ
# -----------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🧊 4th Qube - Specialize in Data Science</h1>
    <p>8 Ana Uzmanlık Alanı • 21 Uçtan Uca Makine Öğrenmesi & Yapay Zeka Projesi</p>
</div>
""", unsafe_allow_html=True)

# Header ile kategori/proje ızgarası arasındaki ayırıcı çizgi
st.divider()

# 1. DURUM: ANA SAYFA (8 ANA KLASÖR -> 4 ÜST + 4 ALT KART DÜZENİ)
if st.session_state.selected_category is None:
    st.markdown('<h3 class="home-category-heading">📁 Proje Kategorisi Seçin</h3>', unsafe_allow_html=True)
    st.write("İncelemek ve canlı tahmin çalıştırmak istediğiniz ana uzmanlık klasörüne tıklayın:")

    # Üst Sıra: İlk 4 Ana Klasör
    top_cols = st.columns(4, gap="medium")
    for idx in range(4):
        cat = CATEGORIES[idx]
        with top_cols[idx]:
            st.markdown(f"""
            <div class="folder-card home-folder-card">
                <div class="folder-icon">{cat['icon']}</div>
                <div class="folder-title">{cat['name']}</div>
                <div class="folder-desc">{cat['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            st.button(
                "📂 Klasörü Aç →",
                key=f"cat_btn_{idx}",
                on_click=select_category,
                args=(cat["name"],),
                use_container_width=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Alt Sıra: Son 4 Ana Klasör
    bottom_cols = st.columns(4, gap="medium")
    for idx in range(4, 8):
        cat = CATEGORIES[idx]
        with bottom_cols[idx - 4]:
            st.markdown(f"""
            <div class="folder-card home-folder-card">
                <div class="folder-icon">{cat['icon']}</div>
                <div class="folder-title">{cat['name']}</div>
                <div class="folder-desc">{cat['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            st.button(
                "📂 Klasörü Aç →",
                key=f"cat_btn_{idx}",
                on_click=select_category,
                args=(cat["name"],),
                use_container_width=True
            )

# 2. DURUM: KATEGORİ İÇİ SAYFA (3 / 2 / 1 PROJE SAYISINA GÖRE DİNAMİK ORTALAMA)
else:
    current_cat = next(c for c in CATEGORIES if c["name"] == st.session_state.selected_category)
    projects = current_cat["projects"]
    num_projects = len(projects)

    with st.container(key="category-navigation"):
        nav_col1, nav_col2 = st.columns([1, 5])
        with nav_col1:
            st.button(
                "⬅️ Ana Klasörlere Dön",
                key="category_back_button",
                on_click=go_home,
                use_container_width=True
            )
        with nav_col2:
            st.markdown(
                f"<h3 class=\"category-page-title\">{current_cat['icon']} {current_cat['name']} Klasörü ({num_projects} Proje)</h3>",
                unsafe_allow_html=True
            )

    st.divider()

    # Proje sayısına göre kartları tam ortaya hizalama
    if num_projects == 3:
        target_cols = st.columns(3, gap="large")
    elif num_projects == 2:
        _, col_a, col_b, _ = st.columns([1, 2, 2, 1], gap="large")
        target_cols = [col_a, col_b]
    else:
        _, col_center, _ = st.columns([1.5, 2, 1.5], gap="large")
        target_cols = [col_center]

    for i, proj in enumerate(projects):
        with target_cols[i]:
            st.markdown(f"""
            <div class="folder-card project-folder-card">
                <div class="folder-icon">{proj['icon']}</div>
                <div class="folder-title">{proj['name']}</div>
                <div class="folder-desc">{proj['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            st.button(
                "▶️ Projeyi Çalıştır",
                key=f"proj_btn_{current_cat['name']}_{i}",
                on_click=select_project,
                args=(proj["name"],),
                use_container_width=True
            )

    # Eğer bir proje seçildiyse hemen altında çalışma alanını aç
    if st.session_state.selected_project is not None:
        st.divider()
        render_project_workspace(current_cat["name"], st.session_state.selected_project)

# -----------------------------------------------------------------------------
# ORTAK FOOTER (TÜM GÖRÜNÜMLERDE)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
/* Streamlit ana konteynerinin varsayılan alt boşluğunu sıfırla */
.block-container {
    padding-bottom: 0rem !important;
}

/* Yalnızca footer önündeki divider'ın alt boşluğunu sıfırla */
.footer-divider {
    margin-top: 1.5rem !important;
    margin-bottom: 0rem !important;
}

/* Ana sayfadaki kategori başlığının üst boşluğunu sıfırla */
.home-category-heading {
    margin-top: 0rem !important;
}

/* Footer kapsayıcısına eşit üst ve alt boşluk (örneğin 1.5rem) ver */
.site-footer-container {
    width: 100%;
    padding-top: 1.5rem;
    padding-bottom: 1.5rem;
    display: flex;
    justify-content: center;
    align-items: center;
}

.site-footer {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    font-size: 0.875rem;
    color: #9ca3af;
}

.github-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 9999px;
    background-color: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #e5e7eb !important;
    text-decoration: none !important;
    font-weight: 500;
    transition: all 0.2s ease;
    outline: none !important;
}

.github-badge:focus,
.github-badge:focus-visible,
.github-badge:active {
    outline: none !important;
    box-shadow: none !important;
}

.github-badge:hover {
    background-color: rgba(255, 255, 255, 0.12);
    border-color: rgba(255, 255, 255, 0.25);
}

.stMarkdown a.github-badge:focus,
.stMarkdown a.github-badge:focus-visible,
.stMarkdown a.github-badge:active {
    outline: none !important;
    box-shadow: none !important;
    border-radius: 9999px !important;
}

.github-badge svg {
    width: 15px;
    height: 15px;
    fill: currentColor;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<hr class="footer-divider">', unsafe_allow_html=True)

st.markdown("""
<div class="site-footer-container">
    <footer class="site-footer">
        <span class="footer-copyright">© 2026 Mustafa Can Seyhan. All rights reserved.</span>
        <span class="footer-separator" aria-hidden="true">•</span>
        <a
            class="github-badge"
            href="https://github.com/mustafa-can-s-tech"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="GitHub: mustafa-can-s-tech (yeni sekmede açılır)"
        >
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 .9a11.1 11.1 0 0 0-3.51 21.63c.56.1.76-.24.76-.54v-2.1c-3.1.67-3.76-1.32-3.76-1.32-.5-1.28-1.24-1.62-1.24-1.62-1.01-.69.08-.68.08-.68 1.12.08 1.71 1.15 1.71 1.15.99 1.7 2.6 1.21 3.23.92.1-.72.39-1.21.71-1.49-2.48-.28-5.09-1.24-5.09-5.52 0-1.22.44-2.21 1.15-2.99-.12-.28-.5-1.42.11-2.95 0 0 .94-.3 3.05 1.14a10.6 10.6 0 0 1 5.55 0c2.11-1.44 3.05-1.14 3.05-1.14.61 1.53.23 2.67.11 2.95.72.78 1.15 1.77 1.15 2.99 0 4.29-2.61 5.23-5.1 5.51.4.35.76 1.03.76 2.08v3.07c0 .3.2.65.77.54A11.1 11.1 0 0 0 12 .9Z"/>
            </svg>
            <span>mustafa-can-s-tech</span>
        </a>
    </footer>
</div>
""", unsafe_allow_html=True)
