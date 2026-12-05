import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import math
import io
import wave
import struct
import base64
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(
    page_title="PL Trader AI 5.0",
    page_icon="📡",
    layout="wide"
)

BASE = "https://data-api.binance.vision/api/v3"

STABLE = set("""
USDC FDUSD TUSD DAI USDP USD1 RLUSD USDE
BUSD PYUSD EUR EURI USDS USDG BFUSD U
RWUSD USDD USDJ USDQ USDT USDF USDTB
AEUR EURC XAUT PAXG WBTC WETH
""".split())

def api(path, params=None):
    r = requests.get(
        BASE + path,
        params=params,
        timeout=12
    )
    if r.status_code in (418, 429):
        raise RuntimeError("Limite da API. Aguarde.")
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=300)
def moedas():
    info = api("/exchangeInfo")

    ativos = {
        s["symbol"]
        for s in info["symbols"]
        if s["status"] == "TRADING"
        and s["quoteAsset"] == "USDT"
        and s.get("isSpotTradingAllowed", False)
        and s["baseAsset"] not in STABLE
        and not s["baseAsset"].endswith(
            ("BULL", "BEAR", "UP", "DOWN", "B")
        )
    }

    lista = [
        t for t in api("/ticker/24hr")
        if t["symbol"] in ativos
        and abs(float(t["lastPrice"])-1) > 0.015
    ]

    lista.sort(
        key=lambda t: float(t["quoteVolume"]),
        reverse=True
    )

    return [t["symbol"] for t in lista[:50]]

@st.cache_data(ttl=60, max_entries=500)
def dados(symbol, intervalo, limite=250):
    raw = api("/klines", {
        "symbol": symbol,
        "interval": intervalo,
        "limit": limite
    })

    df = pd.DataFrame(raw, columns=[
        "Time", "Open", "High", "Low",
        "Close", "Volume", "End", "Quote",
        "Trades", "Buy", "BuyQuote", "Ignore"
    ])

    for c in [
        "Open", "High", "Low",
        "Close", "Volume", "Quote"
    ]:
        df[c] = df[c].astype(float)

    agora = pd.Timestamp.now(tz="UTC")

    df = df[
        df["End"] < agora.timestamp()*1000
    ].copy().reset_index(drop=True)

    if len(df) < 60:
        raise ValueError("Dados insuficientes")

    df["Time"] = pd.to_datetime(
        df["Time"], unit="ms", utc=True
    ).dt.tz_convert("America/Sao_Paulo")

    c = df["Close"]

    df["EMA9"] = c.ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = c.ewm(
        span=21, adjust=False
    ).mean()

    delta = c.diff()

    g = delta.clip(lower=0).ewm(
        alpha=1/14, adjust=False
    ).mean()

    p = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["RSI"] = 100 - 100/(1+g/p)
    df.loc[(g == 0) & (p == 0), "RSI"] = 50

    df["MACD"] = (
        c.ewm(span=12, adjust=False).mean()
        - c.ewm(span=26, adjust=False).mean()
    )

    df["Signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    df["VWAP"] = (
        df["Quote"].rolling(60).sum()
        / df["Volume"].rolling(60).sum()
    )

    df["VolRatio"] = (
        df["Volume"]
        / df["Volume"].shift(1).rolling(20).mean()
    )

    df["Resistencia"] = (
        df["High"].shift(1).rolling(20).max()
    )

    df["Suporte"] = (
        df["Low"].shift(1).rolling(20).min()
    )

    return df

def fresco(u, minutos):
    atraso = (
        pd.Timestamp.now(tz="UTC").timestamp()*1000
        - u["End"]
    )/1000

    return 0 <= atraso <= minutos*60+90

def pontos(u):
    regras = [
        u["EMA9"] > u["EMA21"],
        50 < u["RSI"] < 70,
        u["MACD"] > u["Signal"],
        u["Close"] > u["VWAP"],
        u["VolRatio"] >= 1.5
    ]

    return int(sum(regras)*20)

def tendencia(u):
    if u["EMA9"] > u["EMA21"]:
        return "Alta"
    if u["EMA9"] < u["EMA21"]:
        return "Baixa"
    return "Neutra"

def escanear(symbol):
    try:
        u = dados(symbol, "1m").iloc[-1]
        a = dados(symbol, "5m").iloc[-1]
        b = dados(symbol, "15m").iloc[-1]

        valido = (
            fresco(u, 1)
            and fresco(a, 5)
            and fresco(b, 15)
        )

        evento = "Sem rompimento"

        if not valido:
            evento = "Dados atrasados"
        elif u["Close"] > u["Resistencia"]:
            evento = "Rompimento superior"
        elif u["Close"] < u["Suporte"]:
            evento = "Rompimento inferior"

        return {
            "Moeda": symbol,
            "Preço": float(u["Close"]),
            "Pontos": pontos(u) if valido else None,
            "RSI": round(float(u["RSI"]), 2),
            "1m": tendencia(u),
            "5m": tendencia(a),
            "15m": tendencia(b),
            "Volume x": round(float(u["VolRatio"]), 2),
            "Evento": evento,
            "Vela": str(u["Time"])
        }

    except Exception:
        return {
            "Moeda": symbol,
            "Pontos": None,
            "Evento": "Consulta indisponível"
        }

def som():
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)

        for i in range(11025):
            valor = int(
                6000*math.sin(
                    2*math.pi*880*i/22050
                )
            )
            w.writeframesraw(
                struct.pack("<h", valor)
            )

    audio = base64.b64encode(
        buffer.getvalue()
    ).decode()

    st.markdown(
        f'<audio autoplay src="data:audio/wav;base64,{audio}"></audio>',
        unsafe_allow_html=True
    )

st.title("📡 PL Trader AI 5.0")
st.caption("BINANCE SPOT | LABORATÓRIO DE ANÁLISE")

st.warning(
    "Modo experimental. Pontuação técnica não "
    "representa probabilidade de lucro."
)

if "historico" not in st.session_state:
    st.session_state.historico = []

if "vistos" not in st.session_state:
    st.session_state.vistos = set()

pagina = st.radio(
    "Menu",
    ["Radar", "Gráfico", "Backtest", "Histórico"],
    horizontal=True
)

if pagina == "Radar":

    quantidade = st.selectbox(
        "Quantidade de moedas",
        [10, 20, 30, 50],
        index=1
    )

    auto = st.toggle(
        "Atualização automática (60s)",
        value=True
    )

    audio = st.toggle(
        "Som experimental",
        value=False
    )

    if st.button("Testar som"):
        som()

    @st.fragment(run_every="60s" if auto else None)
    def radar():
        st.button("🔄 Atualizar radar")

        try:
            lista = moedas()[:quantidade]

            with st.spinner("Consultando Binance..."):
                with ThreadPoolExecutor(
                    max_workers=4
                ) as pool:
                    resultados = list(
                        pool.map(escanear, lista)
                    )

            tabela = pd.DataFrame(resultados)

            st.caption(
                "Consulta: " + pd.Timestamp.now(
                    tz="America/Sao_Paulo"
                ).strftime("%H:%M:%S")
            )

            st.dataframe(
                tabela,
                hide_index=True,
                use_container_width=True
            )

            st.subheader("Eventos técnicos")

            novos = 0
            total = 0

            for item in resultados:
                evento = item["Evento"]

                if evento not in [
                    "Rompimento superior",
                    "Rompimento inferior"
                ]:
                    continue

                total += 1

                st.info(
                    item["Moeda"] + " | " + evento
                    + " | Volume: "
                    + str(item["Volume x"]) + "x"
                )

                chave = (
                    item["Moeda"],
                    item["Vela"],
                    evento
                )

                if chave not in st.session_state.vistos:
                    st.session_state.vistos.add(chave)
                    st.session_state.historico.append(item)
                    novos += 1

            if total == 0:
                st.info("Nenhum rompimento detectado.")

            if novos and audio:
                som()

        except Exception as e:
            st.error(str(e))

    radar()

elif pagina == "Gráfico":

    try:
        lista = moedas()

        moeda = st.selectbox(
            "Criptomoeda", lista
        )

        tempo = st.selectbox(
            "Tempo gráfico",
            ["1m", "5m", "15m", "1h"]
        )

        df = dados(moeda, tempo)
        u = df.iloc[-1]

        st.metric(
            "Último fechamento USDT",
            f'{u["Close"]:.8g}'
        )

        st.metric("RSI", f'{u["RSI"]:.2f}')

        st.caption(
            "Vela: " + str(u["Time"])
        )

        minutos = 60 if tempo == "1h" else int(tempo[:-1])

        if fresco(u, minutos):
            st.metric(
                "Pontuação técnica",
                f"{pontos(u)}/100"
            )
        else:
            st.warning("Dados atrasados")

        st.write("Tendência:", tendencia(u))
        st.write("Volume relativo:", round(u["VolRatio"], 2))
        st.write("Suporte:", u["Suporte"])
        st.write("Resistência:", u["Resistencia"])

        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=df["Time"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Velas"
        ))

        for c in ["EMA9", "EMA21", "VWAP"]:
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
            use_container_width=True,
            theme=None
        )

        st.caption(
            "VWAP móvel de 60 velas."
        )

    except Exception as e:
        st.error(str(e))

elif pagina == "Backtest":

    st.subheader("🧪 Teste histórico")

    st.caption(
        "Estratégia experimental de cruzamento "
        "EMA9/EMA21. Compra simulada na abertura "
        "da vela seguinte ao cruzamento."
    )

    moeda = st.selectbox(
        "Moeda para teste",
        ["BTCUSDT", "ETHUSDT", "SOLUSDT",
         "BNBUSDT", "XRPUSDT"]
    )

    tempo = st.selectbox(
        "Intervalo",
        ["1m", "5m", "15m", "1h"]
    )

    capital = st.number_input(
        "Capital fictício USDT",
        min_value=10.0,
        value=100.0
    )

    taxa = st.number_input(
        "Taxa por lado (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.1
    )/100

    slip = st.number_input(
        "Slippage por lado (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.05
    )/100

    if st.button("Executar backtest"):
        try:
            df = dados(moeda, tempo, 1000)

            saldo = capital
            quantidade = 0
            entrada = 0
            operacoes = []
            curva = [capital]

            for i in range(60, len(df)):
                anterior = df.iloc[i-2]
                sinal = df.iloc[i-1]
                atual = df.iloc[i]

                alta = (
                    anterior["EMA9"] <= anterior["EMA21"]
                    and sinal["EMA9"] > sinal["EMA21"]
                )

                baixa = (
                    anterior["EMA9"] >= anterior["EMA21"]
                    and sinal["EMA9"] < sinal["EMA21"]
                )

                if quantidade == 0 and alta:
                    entrada = saldo
                    quantidade = (
                        saldo*(1-taxa)
                        / (atual["Open"]*(1+slip))
                    )

                elif quantidade > 0 and baixa:
                    saldo = (
                        quantidade*atual["Open"]
                        *(1-slip)*(1-taxa)
                    )

                    operacoes.append(saldo-entrada)
                    quantidade = 0

                patrimonio = (
                    quantidade*atual["Close"]
                    *(1-slip)*(1-taxa)
                    if quantidade > 0 else saldo
                )

                curva.append(patrimonio)

            if quantidade > 0:
                saldo = (
                    quantidade*df.iloc[-1]["Close"]
                    *(1-slip)*(1-taxa)
                )
                operacoes.append(saldo-entrada)

            total = len(operacoes)
            ganhos = sum(x > 0 for x in operacoes)

            acerto = (
                ganhos/total*100 if total else 0
            )

            serie = pd.Series(curva)
            queda = (
                (serie/serie.cummax()-1).min()*100
            )

            st.metric(
                "Saldo final simulado",
                f"{saldo:.2f} USDT"
            )

            st.metric(
                "Resultado líquido",
                f"{saldo-capital:+.2f} USDT"
            )

            st.metric("Operações encerradas", total)

            st.metric(
                "Taxa de acerto histórica",
                f"{acerto:.1f}%" if total else "N/A"
            )

            st.metric(
                "Queda máxima simulada",
                f"{queda:.2f}%"
            )

            st.line_chart(serie)

            st.caption(
                f"Período: {df.iloc[60]['Time']} "
                f"até {df.iloc[-1]['Time']}"
            )

            st.warning(
                "Resultado histórico não garante lucro. "
                "Este teste avalia apenas cruzamentos "
                "de médias, não todos os alertas do radar."
            )

        except Exception as e:
            st.error(str(e))

elif pagina == "Histórico":

    st.subheader("📋 Eventos registrados")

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
            file_name="historico_PL.csv",
            mime="text/csv"
        )

    else:
        st.info("Nenhum evento nesta sessão.")

    st.caption(
        "Exporte antes de fechar o aplicativo. "
        "O histórico não é permanente."
    )
