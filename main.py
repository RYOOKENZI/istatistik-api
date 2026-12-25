from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# MEVCUT ROUTER'LARINIZ
from routers import normality
from routers import variance  
from routers import t_tests   
from routers import z_tests
from routers import wilcoxon_tests
from routers import proportion_tests
from routers import sign_tests
from routers import independent_t_tests
from routers import paired_t_tests
from routers import independent_z_tests
from routers import mann_whitney
from routers import mcnemar
from routers import anova
from routers import two_way_anova
from routers import kruskal_wallis
from routers import friedman
from routers import pearson
from routers import spearman
from routers import kendall
from routers import simple_linear_regression
from routers import multiple_linear_regression
from routers import logistic_regression
from routers import kaplan_meier
from routers import log_rank
from routers import cox_regression

# --- YENİ EKLENEN: ZAMAN SERİSİ ROUTER'LARI ---
from routers import ts_stationarity
from routers import ts_autocorrelation
from routers import ts_decomposition
from routers import ts_modeling
from routers import ts_diagnostics
from routers import ts_forecast
from routers import ts_volatility
from routers import ts_advanced
# ----------------------------------------------

# --- YENİ EKLENEN: NLP / ADE-RADAR ROUTER ---
from routers import ade
# --------------------------------------------

app = FastAPI(
    title="StatLabseu API Motoru",
    description="İstatistiksel analizler için veri işleme ve test motoru",
    version="1.0.0"
)

# GÜVENLİ CORS AYARI (Sadece senin sitelerine izin verir)
origins = [
    "https://statlabseu.com",
    "https://www.statlabseu.com",
    "http://localhost:5500",    # VS Code Live Server
    "http://127.0.0.1:5500",
    "http://localhost:3000",    # React/Vue port
    "http://127.0.0.1:8000"     # API test port
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# MEVCUT ROUTER'LARI PROJEYE DAHİL ET
app.include_router(normality.router)
app.include_router(variance.router)
app.include_router(t_tests.router) 
app.include_router(z_tests.router)
app.include_router(wilcoxon_tests.router)
app.include_router(proportion_tests.router)
app.include_router(sign_tests.router)
app.include_router(independent_t_tests.router)
app.include_router(paired_t_tests.router)
app.include_router(independent_z_tests.router)
app.include_router(mann_whitney.router)
app.include_router(mcnemar.router)
app.include_router(anova.router)
app.include_router(two_way_anova.router)
app.include_router(kruskal_wallis.router)
app.include_router(friedman.router)
app.include_router(pearson.router)
app.include_router(spearman.router)
app.include_router(kendall.router)
app.include_router(simple_linear_regression.router)
app.include_router(multiple_linear_regression.router)
app.include_router(logistic_regression.router)
app.include_router(kaplan_meier.router)
app.include_router(log_rank.router)
app.include_router(cox_regression.router)

# --- YENİ EKLENEN: ZAMAN SERİSİ ROUTER'LARI DAHİL ET ---
app.include_router(ts_stationarity.router)
app.include_router(ts_autocorrelation.router)
app.include_router(ts_decomposition.router)
app.include_router(ts_modeling.router)
app.include_router(ts_diagnostics.router)
app.include_router(ts_forecast.router)
app.include_router(ts_volatility.router)
app.include_router(ts_advanced.router)
# -------------------------------------------------------

# --- YENİ EKLENEN: NLP / ADE-RADAR ROUTER DAHİL ET ---
app.include_router(ade.router)
# -----------------------------------------------------


@app.get("/")
async def root():
    # Tarayıcıda API'nin kök dizinine girildiğinde görünen mesaj
    return {
        "mesaj": "StatLabseu API Motoru Sorunsuz Çalışıyor!",
        "versiyon": "1.0.0",
        "durum": "Aktif"
    }

@app.get("/health")
async def health():
    # Sunucunun ayakta olup olmadığını kontrol eden sağlık uç noktası
    return {"status": "ok"}
