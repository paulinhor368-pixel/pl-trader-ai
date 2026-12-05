import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(
    page_title="PL Trader AI 4.0",
    page_icon="📡",
    layout="wide"
)

st.title("📡 PL Trader AI 4.0")
st.caption("BINANCE PRO | SCALPING SPOT")

BASE = "https://data-api.binance.vision/api/v3"

STABLE = {
    "USDC", "FDUSD", "TUSD", "DAI",
    "USDP", "USD1", "RLUSD", "USDE",
    "BUSD", "PYUSD", "EUR", "EURI",
    "USDS", "USDG", "BFUSD"
}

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
        and s["baseAsset"] not in STABLE
        and s.get("isSpotTradingAllowed", False)
    }

    lista = [
        t for t in api("/ticker/24hr")
        if t["symbol"] in ativos
    ]

    lista.sort(
        key=lambda t: float(t["quoteVolume"]),
        reverse=True
    )

    return [t["symbol"] for t in lista[:20]]

@st.cache_data(ttl=60)
def analisar(symbol, intervalo):
    dados = api("/klines", {
        "symbol": symbol,
        "interval": intervalo,
        "limit": 200
    })

    df = pd.DataFrame(dados, columns=[
        "Time", "Open", "High", "Low",
        "Close", "Volume", "End", "Quote",
        "Trades", "Buy", "BuyQuote", "Ignore"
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

    df.loc[
        (ganho == 0) & (perda == 0), "RSI"
    ] = 50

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

def atualizado(u, minutos):
    atraso = (
        pd.Timestamp.now(tz="UTC").timestamp()*1000
        - u["End"]
    ) / 1000

    return atraso <= minutos*60*2 + 30

def escanear(symbol):
    try:
        u = analisar(symbol, "1m").iloc[-1]
        u5 = analisar(symbol, "5m").iloc[-1]
        u15 = analisar(symbol, "15m").iloc[-1]

        t1 = tendencia(u)
        t5 = tendencia(u5)
        t15 = tendencia(u15)

        evento = "Sem rompimento"

        if not (
            atualizado(u, 1)
            and atualizado(u5, 5)
            and atualizado(u15, 15)
        ):
            evento = "Dados atrasados"

        elif u["Close"] > u["Resistencia"]:
            evento = "Rompimento superior"

        elif u["Close"] < u["Suporte"]:
            evento = "Rompimento inferior"

        alinhamento = "Misto"

        if t1 == t5 == t15 == "Alta":
            alinhamento = "Alta alinhada"

        elif t1 == t5 == t15 == "Baixa":
            alinhamento = "Baixa alinhada"

        if evento == "Dados atrasados":
            alinhamento = "Indisponível"

        return {
            "Moeda": symbol,
            "Preço": float(u["Close"]),
            "RSI": round(float(u["RSI"]), 2),
            "1m": t1,
            "5m": t5,
            "15m": t15,
            "Volume x": round(float(u["VolRatio"]), 2),
            "Alinhamento": alinhamento,
            "Evento": evento,
            "Vela": str(u["Time"])
        }

    except Exception:
        return {
            "Moeda": symbol,
            "Evento": "Falha na consulta"
        }

if "historico" not in st.session_state:
    st.session_state.historico = []

auto = st.toggle(
    "Atualização automática a cada 60s",
    value=True
)

st.info(
    "Monitoramento experimental. "
    "Nenhuma ordem real é executada."
)

@st.fragment(run_every="60s" if auto else None)
def radar():
    if st.button("🔄 Atualizar radar"):
        analisar.clear()
        moedas.clear()

    try:
        lista = moedas()

        if not lista:
            st.warning("Nenhuma moeda disponível.")
            return

        with st.spinner("Analisando criptomoedas..."):
            with ThreadPoolExecutor(max_workers=4) as pool:
                resultados = list(pool.map(
                    escanear, lista
                ))

        tabela = pd.DataFrame(resultados)

        st.subheader("📡 Radar inteligente")

        st.caption(
            "Atualizado: " + pd.Timestamp.now(
                tz="America/Sao_Paulo"
            ).strftime("%H:%M:%S")
        )

        st.dataframe(
            tabela,
            hide_index=True,
            use_container_width=True
        )

        st.subheader("🔔 Alertas técnicos")

        total = 0

        for item in resultados:
            evento = item.get("Evento", "")

            if evento not in [
                "Rompimento superior",
                "Rompimento inferior"
            ]:
                continue

            total += 1

            st.warning(
                item["Moeda"] + " | " + evento
                + " | Volume: "
                + str(item["Volume x"]) + "x"
            )

            registro = {
                "Moeda": item["Moeda"],
                "Vela": item["Vela"],
                "Evento": evento,
                "Preço": item["Preço"]
            }

            if registro not in st.session_state.historico:
                st.session_state.historico.append(registro)

        if total == 0:
            st.info("Nenhum rompimento detectado.")

        st.subheader("📊 Análise detalhada")

        moeda = st.selectbox(
            "Criptomoeda", lista
        )

        tempo = st.selectbox(
            "Tempo gráfico",
            ["1m", "5m", "15m"]
        )

        df = analisar(moeda, tempo)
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

        if not atualizado(u, int(tempo[:-1])):
            st.warning("Cotação atrasada.")

        st.write("Tendência:", tendencia(u))
        st.write(
            "EMA9 acima da EMA21:",
            "Sim" if u["EMA9"] > u["EMA21"] else "Não"
        )
        st.write(
            "MACD acima do sinal:",
            "Sim" if u["MACD"] > u["Signal"] else "Não"
        )
        st.write(
            "Volume relativo:",
            f'{u["VolRatio"]:.2f}x'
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
            fig, use_container_width=True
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

st.divider()
st.subheader("🧪 Simulador de operações")

capital = st.number_input(
    "Capital fictício em USDT",
    min_value=1.0,
    value=100.0
)

variacao = st.number_input(
    "Variação simulada do preço (%)",
    min_value=-100.0,
    value=0.0,
    step=0.1
)

taxa = st.number_input(
    "Taxa por operação (%)",
    min_value=0.0,
    max_value=10.0,
    value=0.1,
    step=0.01
)

f = taxa/100

final = capital*(1-f)*(1+variacao/100)*(1-f)
resultado = final-capital

st.metric(
    "Saldo simulado",
    f"{final:.2f} USDT",
    f"{resultado:+.2f} USDT"
)

st.caption(
    "Simulação de compra e venda spot. "
    "Não inclui spread ou slippage."
)

st.divider()
st.subheader("📋 Histórico de eventos")

if st.session_state.historico:
    hist = pd.DataFrame(
        st.session_state.historico
    )

    st.dataframe(
        hist,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Baixar histórico CSV",
        hist.to_csv(index=False),
        file_name="historico_trader.csv",
        mime="text/csv"
    )

else:
    st.info("Nenhum evento registrado na sessão.")
