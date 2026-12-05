import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="PL Trader AI 2.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 PL Trader AI 2.0")
st.caption("BINANCE SPOT | SCALPING")

BASE = "https://data-api.binance.vision/api/v3"

@st.cache_data(ttl=30)
def api(endpoint, params=None):
    r = requests.get(
        BASE + endpoint,
        params=params,
        timeout=10
    )
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=30)
def analisar(moeda, tempo):
    dados = api("/klines", {
        "symbol": moeda,
        "interval": tempo,
        "limit": 200
    })

    df = pd.DataFrame(dados, columns=[
        "Time", "Open", "High", "Low",
        "Close", "Volume", "End",
        "Quote", "Trades", "Buy",
        "BuyQuote", "Ignore"
    ])

    for c in ["Open", "High", "Low",
              "Close", "Volume"]:
        df[c] = df[c].astype(float)

    df["Time"] = pd.to_datetime(
        df["Time"], unit="ms", utc=True
    ).dt.tz_convert("America/Sao_Paulo")

    df = df[df["End"] <
        pd.Timestamp.now(tz="UTC").timestamp()*1000
    ].copy()

    df["EMA9"] = df["Close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = df["Close"].diff()

    ganho = delta.clip(lower=0).ewm(
        alpha=1/14, adjust=False
    ).mean()

    perda = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["RSI"] = 100 - 100/(1+ganho/perda)

    df["MACD"] = (
        df["Close"].ewm(span=12, adjust=False).mean()
        - df["Close"].ewm(span=26, adjust=False).mean()
    )

    df["Signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    tp = (df["High"] + df["Low"] + df["Close"])/3
    dia = df["Time"].dt.tz_convert("UTC").dt.date

    df["VWAP"] = (
        (tp*df["Volume"]).groupby(dia).cumsum()
        / df["Volume"].groupby(dia).cumsum()
    )

    df["VolumeMedio"] = df["Volume"].shift(1).rolling(20).mean()

    return df

def tendencia(u):
    if (
        u["EMA9"] > u["EMA21"]
        and 50 < u["RSI"] < 70
        and u["MACD"] > u["Signal"]
        and u["Close"] > u["VWAP"]
    ):
        return "🟢 Alta"

    if (
        u["EMA9"] < u["EMA21"]
        and 30 < u["RSI"] < 50
        and u["MACD"] < u["Signal"]
        and u["Close"] < u["VWAP"]
    ):
        return "🔴 Baixa"

    return "🟡 Aguardar"

moeda = st.selectbox(
    "Criptomoeda",
    ["BTCUSDT", "ETHUSDT", "SOLUSDT",
     "BNBUSDT", "XRPUSDT", "DOGEUSDT",
     "ADAUSDT", "PEPEUSDT", "LINKUSDT",
     "AVAXUSDT"]
)

tempo = st.selectbox(
    "Tempo gráfico",
    ["1m", "3m", "5m", "15m"]
)

auto = st.toggle(
    "Atualização automática (30 segundos)",
    value=True
)

st.warning(
    "Análise experimental. Não garante lucro."
)

@st.fragment(run_every="30s" if auto else None)
def painel():
    st.button("🔄 Atualizar análise")

    try:
        df = analisar(moeda, tempo)
        u = df.iloc[-1]

        st.caption(
            "Última vela fechada: " + str(u["Time"])
        )

        a, b = st.columns(2)

        a.metric(
            "Preço USDT",
            f'{u["Close"]:.8g}'
        )

        b.metric(
            "RSI",
            f'{u["RSI"]:.2f}'
        )

        st.subheader("Análise técnica")

        sinal = tendencia(u)

        if sinal == "🟢 Alta":
            st.success(sinal)
        elif sinal == "🔴 Baixa":
            st.error(sinal)
        else:
            st.info(sinal)

        if u["Volume"] > u["VolumeMedio"]*2:
            st.warning("⚡ Volume acima da média")

        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=df["Time"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Velas"
        ))

        for indicador in ["EMA9", "EMA21", "VWAP"]:
            fig.add_trace(go.Scatter(
                x=df["Time"],
                y=df[indicador],
                name=indicador
            ))

        fig.update_layout(
            template="plotly_dark",
            xaxis_rangeslider_visible=False,
            height=450,
            margin=dict(l=5,r=5,t=20,b=5)
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

        st.subheader("Suporte e resistência")

        st.write(
            "Suporte:",
            f'{df["Low"].tail(20).min():.8g}'
        )

        st.write(
            "Resistência:",
            f'{df["High"].tail(20).max():.8g}'
        )

        st.subheader("📡 Radar Binance")

        tickers = api("/ticker/24hr")

        lista = [
            t for t in tickers
            if t["symbol"].endswith("USDT")
        ]

        lista.sort(
            key=lambda t: float(t["quoteVolume"]),
            reverse=True
        )

        radar = []

        for t in lista[:20]:
            radar.append({
                "Moeda": t["symbol"],
                "Preço": t["lastPrice"],
                "24h %": round(
                    float(t["priceChangePercent"]), 2
                ),
                "Volume USDT": round(
                    float(t["quoteVolume"]), 2
                )
            })

        st.dataframe(
            pd.DataFrame(radar),
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:
        st.error(f"Erro ao consultar Binance: {e}")

painel()
