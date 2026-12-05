import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(
    page_title="PL Trader AI 3.0",
    page_icon="📡",
    layout="wide"
)

st.title("📡 PL Trader AI 3.0")
st.caption("BINANCE SPOT | RADAR INTELIGENTE")

BASE = "https://data-api.binance.vision/api/v3"

def api(endpoint, params=None):
    r = requests.get(
        BASE + endpoint,
        params=params,
        timeout=15
    )
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=300)
def moedas():
    info = api("/exchangeInfo")
    ativos = {
        s["symbol"] for s in info["symbols"]
        if s["status"] == "TRADING"
        and s["quoteAsset"] == "USDT"
        and s["isSpotTradingAllowed"]
    }

    dados = api("/ticker/24hr")
    lista = [
        x for x in dados
        if x["symbol"] in ativos
    ]

    lista.sort(
        key=lambda x: float(x["quoteVolume"]),
        reverse=True
    )

    return [x["symbol"] for x in lista[:20]]

@st.cache_data(ttl=30)
def analisar(symbol, intervalo):
    dados = api("/klines", {
        "symbol": symbol,
        "interval": intervalo,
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

    agora = pd.Timestamp.now(tz="UTC")

    df = df[
        df["End"] < agora.timestamp()*1000
    ].copy()

    if len(df) < 50:
        raise ValueError("Dados insuficientes")

    df["Time"] = pd.to_datetime(
        df["Time"], unit="ms", utc=True
    ).dt.tz_convert("America/Sao_Paulo")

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

    df["VolRatio"] = (
        df["Volume"] /
        df["Volume"].shift(1).rolling(20).mean()
    )

    df["Resistencia"] = (
        df["High"].shift(1).rolling(20).max()
    )

    df["Suporte"] = (
        df["Low"].shift(1).rolling(20).min()
    )

    return df

def tendencia(u):
    if (
        u["EMA9"] > u["EMA21"]
        and 50 < u["RSI"] < 70
        and u["MACD"] > u["Signal"]
    ):
        return "Alta"

    if (
        u["EMA9"] < u["EMA21"]
        and 30 < u["RSI"] < 50
        and u["MACD"] < u["Signal"]
    ):
        return "Baixa"

    return "Neutra"

def escanear(symbol, intervalo):
    try:
        df = analisar(symbol, intervalo)
        u = df.iloc[-1]

        confirmacao = analisar(symbol, "15m")
        t15 = tendencia(confirmacao.iloc[-1])
        t = tendencia(u)

        atraso = (
            pd.Timestamp.now(tz="UTC").timestamp()*1000
            - u["End"]
        ) / 1000

        segundos = int(intervalo[:-1])*60

        evento = "Sem rompimento"

        if atraso > segundos*2 + 30:
            evento = "Dados atrasados"

        elif u["Close"] > u["Resistencia"]:
            evento = "Rompimento superior"

        elif u["Close"] < u["Suporte"]:
            evento = "Rompimento inferior"

        return {
            "Moeda": symbol,
            "Preço USDT": float(u["Close"]),
            "RSI": round(float(u["RSI"]), 2),
            "Tendência": t,
            "Tendência 15m": t15,
            "Volume x média": round(
                float(u["VolRatio"]), 2
            ),
            "Evento": evento
        }

    except Exception:
        return {
            "Moeda": symbol,
            "Evento": "Falha na consulta"
        }

intervalo = st.selectbox(
    "Tempo gráfico",
    ["1m", "3m", "5m"]
)

auto = st.toggle(
    "Atualização automática (60 segundos)",
    value=True
)

st.info(
    "Monitoramento experimental. "
    "Nenhuma ordem é executada."
)

@st.fragment(run_every="60s" if auto else None)
def radar():
    st.button("🔄 Atualizar radar")

    try:
        lista = moedas()

        with st.spinner("Analisando mercado..."):
            with ThreadPoolExecutor(max_workers=4) as pool:
                resultados = list(pool.map(
                    lambda s: escanear(s, intervalo),
                    lista
                ))

        tabela = pd.DataFrame(resultados)

        st.subheader("📡 Radar de 20 criptomoedas")

        st.caption(
            "Atualizado: " + str(
                pd.Timestamp.now(
                    tz="America/Sao_Paulo"
                ).strftime("%H:%M:%S")
            )
        )

        st.dataframe(
            tabela,
            hide_index=True,
            use_container_width=True
        )

        st.subheader("🔔 Eventos técnicos")

        eventos = tabela[
            tabela["Evento"].isin([
                "Rompimento superior",
                "Rompimento inferior"
            ])
        ]

        if eventos.empty:
            st.info("Nenhum rompimento detectado.")

        else:
            for _, linha in eventos.iterrows():
                st.warning(
                    linha["Moeda"] + " | "
                    + linha["Evento"]
                    + " | Volume: "
                    + str(linha["Volume x média"])
                    + "x"
                )

        st.subheader("📊 Gráfico detalhado")

        moeda = st.selectbox(
            "Selecione uma criptomoeda",
            lista
        )

        df = analisar(moeda, intervalo)
        u = df.iloc[-1]

        a, b = st.columns(2)

        a.metric(
            "Preço USDT",
            f'{u["Close"]:.8g}'
        )

        b.metric(
            "RSI",
            f'{u["RSI"]:.2f}'
        )

        st.caption(
            "Última vela: " + str(u["Time"])
        )

        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=df["Time"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Velas"
        ))

        for c in ["EMA9", "EMA21"]:
            fig.add_trace(go.Scatter(
                x=df["Time"],
                y=df[c],
                name=c
            ))

        fig.update_layout(
            template="plotly_dark",
            height=450,
            xaxis_rangeslider_visible=False,
            margin=dict(l=5,r=5,t=20,b=5)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.write(
            "Suporte:",
            f'{u["Suporte"]:.8g}'
        )

        st.write(
            "Resistência:",
            f'{u["Resistencia"]:.8g}'
        )

    except Exception as e:
        st.error(f"Erro na consulta: {e}")

radar()
    
