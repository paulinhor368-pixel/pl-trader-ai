import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import time
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(
    page_title="PL Trader AI 6.0",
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

ESTRATEGIAS = [
    "EMA 9/21",
    "EMA + RSI",
    "MACD + RSI",
    "Rompimento + Volume",
    "VWAP + EMA",
    "Multitemporal"
]

SEGUNDOS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400
}

def api(path, params=None):
    r = requests.get(
        BASE + path,
        params=params,
        timeout=20
    )

    if r.status_code in (418, 429):
        raise RuntimeError(
            "Limite da Binance atingido. Aguarde."
        )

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
    }

    lista = [
        t for t in api("/ticker/24hr")
        if t["symbol"] in ativos
    ]

    lista.sort(
        key=lambda t: float(t["quoteVolume"]),
        reverse=True
    )

    return [t["symbol"] for t in lista[:50]]

def indicadores(df):
    df = df.copy()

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

    df["RSI"] = 100-100/(1+g/p)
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

def converter(raw):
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
    ].copy()

    df["Time"] = pd.to_datetime(
        df["Time"], unit="ms", utc=True
    )

    df = df.drop_duplicates("Time")
    df = df.sort_values("Time")
    df = df.reset_index(drop=True)

    return indicadores(df)

@st.cache_data(ttl=60, max_entries=300)
def recente(symbol, intervalo):
    raw = api("/klines", {
        "symbol": symbol,
        "interval": intervalo,
        "limit": 250
    })

    df = converter(raw)

    if len(df) < 100:
        raise ValueError("Dados insuficientes")

    return df

@st.cache_data(ttl=900, max_entries=20)
def historico(symbol, intervalo, dias):
    fim = int(
        pd.Timestamp.now(tz="UTC").timestamp()*1000
    )

    passo = SEGUNDOS[intervalo]*1000

    inicio = fim-dias*86400000

    # Dados extras para aquecer indicadores.
    cursor = inicio-250*passo

    raw = []

    while cursor < fim:
        lote = api("/klines", {
            "symbol": symbol,
            "interval": intervalo,
            "startTime": cursor,
            "endTime": fim,
            "limit": 1000
        })

        if not lote:
            break

        raw.extend(lote)

        proximo = int(lote[-1][0])+passo

        if proximo <= cursor:
            break

        cursor = proximo

        if len(lote) < 1000:
            break

        time.sleep(0.15)

    if not raw:
        raise ValueError("Histórico indisponível")

    df = converter(raw)

    df = df[
        df["Time"] >= pd.to_datetime(
            inicio, unit="ms", utc=True
        )
    ].reset_index(drop=True)

    if len(df) < 200:
        raise ValueError("Histórico insuficiente")

    return df

def multitemporal(df, symbol, intervalo, dias):
    if intervalo in ["1m", "5m"]:
        maior = "15m"
    elif intervalo == "15m":
        maior = "1h"
    else:
        maior = "4h"

    h = historico(symbol, maior, dias+2)

    h = h[["End", "EMA9", "EMA21"]].copy()

    h = h.rename(columns={
        "EMA9": "EMA9Maior",
        "EMA21": "EMA21Maior"
    })

    return pd.merge_asof(
        df.sort_values("End"),
        h.sort_values("End"),
        on="End",
        direction="backward"
    )

def sinais(df, nome):
    c = df["Close"]
    e9 = df["EMA9"]
    e21 = df["EMA21"]
    rsi = df["RSI"]
    macd = df["MACD"]
    sig = df["Signal"]

    cruzou = (
        (e9 > e21)
        & (e9.shift(1) <= e21.shift(1))
    )

    if nome == "EMA 9/21":
        entrada = cruzou
        saida = e9 < e21

    elif nome == "EMA + RSI":
        cond = (
            (e9 > e21)
            & (rsi > 50)
            & (rsi < 65)
        )

        entrada = cond & ~cond.shift(
            1, fill_value=False
        )

        saida = (e9 < e21) | (rsi < 45)

    elif nome == "MACD + RSI":
        entrada = (
            (macd > sig)
            & (macd.shift(1) <= sig.shift(1))
            & (rsi > 50)
            & (rsi < 70)
        )

        saida = macd < sig

    elif nome == "Rompimento + Volume":
        entrada = (
            (c > df["Resistencia"])
            & (df["VolRatio"] >= 1.5)
        )

        saida = c < e21

    elif nome == "VWAP + EMA":
        cond = (
            (c > df["VWAP"])
            & (e9 > e21)
        )

        entrada = cond & ~cond.shift(
            1, fill_value=False
        )

        saida = c < df["VWAP"]

    else:
        cond = (
            (e9 > e21)
            & (df["EMA9Maior"] > df["EMA21Maior"])
            & (rsi > 50)
            & (rsi < 70)
        )

        entrada = cond & ~cond.shift(
            1, fill_value=False
        )

        saida = (
            (e9 < e21)
            | (df["EMA9Maior"] < df["EMA21Maior"])
        )

    return (
        entrada.fillna(False).tolist(),
        saida.fillna(False).tolist()
    )

def backtest(
    df, nome, capital,
    taxa, slip, stop, alvo,
    exposicao
):
    df = df.reset_index(drop=True)

    entradas, saidas = sinais(df, nome)

    saldo = capital
    qtd = 0.0
    entrada = 0.0
    custo = 0.0
    curva = [capital]
    trades = []

    def fechar(preco):
        nonlocal saldo, qtd, custo

        recebido = qtd*preco*(1-slip)*(1-taxa)

        saldo += recebido
        trades.append(recebido-custo)

        qtd = 0.0
        custo = 0.0

    for i in range(1, len(df)):
        u = df.iloc[i]

        abertura = float(u["Open"])
        minima = float(u["Low"])
        maxima = float(u["High"])

        if qtd > 0 and saidas[i-1]:
            fechar(abertura)

        elif qtd == 0 and entradas[i-1]:
            custo = saldo*exposicao

            entrada = abertura*(1+slip)

            qtd = custo*(1-taxa)/entrada

            saldo -= custo

        if qtd > 0:
            nivel_stop = entrada*(1-stop)
            nivel_alvo = entrada*(1+alvo)

            if abertura <= nivel_stop:
                fechar(abertura)

            elif abertura >= nivel_alvo:
                fechar(nivel_alvo)

            elif minima <= nivel_stop:
                fechar(nivel_stop)

            elif maxima >= nivel_alvo:
                fechar(nivel_alvo)

        patrimonio = saldo

        if qtd > 0:
            patrimonio += (
                qtd*float(u["Close"])
                *(1-slip)*(1-taxa)
            )

        curva.append(patrimonio)

    if qtd > 0:
        fechar(float(df.iloc[-1]["Close"]))

    curva[-1] = saldo

    total = len(trades)
    ganhos = [x for x in trades if x > 0]
    perdas = [x for x in trades if x < 0]

    serie = pd.Series(curva)

    drawdown = (
        (serie/serie.cummax()-1).min()*100
    )

    pf = (
        sum(ganhos)/abs(sum(perdas))
        if perdas else None
    )

    resultado = {
        "Estratégia": nome,
        "Saldo USDT": round(saldo, 2),
        "Retorno %": round(
            (saldo/capital-1)*100, 2
        ),
        "Operações": total,
        "Acerto %": round(
            len(ganhos)/total*100, 2
        ) if total else None,
        "Drawdown %": round(drawdown, 2),
        "Profit Factor": round(
            pf, 2
        ) if pf is not None else None
    }

    return resultado, curva

def tendencia(u):
    if u["EMA9"] > u["EMA21"]:
        return "Alta"
    if u["EMA9"] < u["EMA21"]:
        return "Baixa"
    return "Neutra"

def pontos(u):
    regras = [
        u["EMA9"] > u["EMA21"],
        50 < u["RSI"] < 70,
        u["MACD"] > u["Signal"],
        u["Close"] > u["VWAP"],
        u["VolRatio"] >= 1.5
    ]

    return int(sum(regras)*20)

def fresco(u, intervalo):
    agora = pd.Timestamp.now(
        tz="UTC"
    ).timestamp()*1000

    atraso = (agora-u["End"])/1000

    return (
        0 <= atraso <= SEGUNDOS[intervalo]+90
    )

def escanear(symbol):
    try:
        u = recente(symbol, "1m").iloc[-1]
        a = recente(symbol, "5m").iloc[-1]
        b = recente(symbol, "15m").iloc[-1]

        valido = (
            fresco(u, "1m")
            and fresco(a, "5m")
            and fresco(b, "15m")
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
            "Evento": "Consulta indisponível"
        }

st.title("📡 PL Trader AI 6.0")
st.caption("BINANCE SPOT | LABORATÓRIO DE ESTRATÉGIAS")

st.warning(
    "Ambiente experimental. "
    "Nenhuma ordem real é executada."
)

if "eventos" not in st.session_state:
    st.session_state.eventos = []

if "vistos" not in st.session_state:
    st.session_state.vistos = set()

pagina = st.radio(
    "Menu",
    ["Radar", "Gráfico", "Backtest Pro", "Histórico"],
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

    @st.fragment(
        run_every="60s" if auto else None
    )
    def radar():
        st.button("Atualizar radar")

        try:
            lista = moedas()[:quantidade]

            with st.spinner("Consultando Binance"):
                with ThreadPoolExecutor(
                    max_workers=4
                ) as pool:
                    resultados = list(
                        pool.map(escanear, lista)
                    )

            tabela = pd.DataFrame(resultados)

            st.caption(
                "Consulta: "
                + pd.Timestamp.now(
                    tz="America/Sao_Paulo"
                ).strftime("%H:%M:%S")
            )

            st.dataframe(
                tabela,
                hide_index=True,
                use_container_width=True
            )

            st.subheader("Alertas técnicos")

            total = 0

            for item in resultados:
                if item["Evento"] not in [
                    "Rompimento superior",
                    "Rompimento inferior"
                ]:
                    continue

                total += 1

                st.info(
                    item["Moeda"]
                    + " | " + item["Evento"]
                    + " | Volume "
                    + str(item["Volume x"]) + "x"
                )

                chave = (
                    item["Moeda"],
                    item["Vela"],
                    item["Evento"]
                )

                if chave not in st.session_state.vistos:
                    st.session_state.vistos.add(chave)
                    st.session_state.eventos.append(item)

            if not total:
                st.info("Nenhum rompimento detectado")

        except Exception as e:
            st.error(str(e))

    radar()

elif pagina == "Gráfico":

    try:
        moeda = st.selectbox(
            "Criptomoeda", moedas()
        )

        tempo = st.selectbox(
            "Tempo gráfico",
            ["1m", "5m", "15m", "1h"]
        )

        st.button("Atualizar gráfico")

        df = recente(moeda, tempo)
        u = df.iloc[-1]

        st.metric(
            "Último fechamento USDT",
            f'{u["Close"]:.8g}'
        )

        st.metric("RSI", f'{u["RSI"]:.2f}')

        if fresco(u, tempo):
            st.metric(
                "Pontuação técnica",
                f"{pontos(u)}/100"
            )
        else:
            st.warning("Dados atrasados")

        st.caption(
            "Vela: " + str(
                u["Time"].tz_convert(
                    "America/Sao_Paulo"
                )
            )
        )

        st.write("Tendência:", tendencia(u))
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

        st.caption("VWAP móvel de 60 velas.")

    except Exception as e:
        st.error(str(e))

elif pagina == "Backtest Pro":

    st.subheader("🧪 Comparador de estratégias")

    st.caption(
        "70% desenvolvimento e 30% validação "
        "cronológica fora da amostra."
    )

    selecionadas = st.multiselect(
        "Criptomoedas",
        [
            "BTCUSDT", "ETHUSDT", "SOLUSDT",
            "BNBUSDT", "XRPUSDT", "DOGEUSDT",
            "ADAUSDT", "LINKUSDT", "AVAXUSDT"
        ],
        default=["BTCUSDT"]
    )

    tempo = st.selectbox(
        "Tempo gráfico",
        ["1m", "5m", "15m", "1h"],
        index=1
    )

    dias = st.selectbox(
        "Período histórico",
        [7, 15, 30],
        index=2
    )

    capital = st.number_input(
        "Capital fictício USDT",
        min_value=10.0,
        value=100.0
    )

    exposicao = st.slider(
        "Capital utilizado por operação (%)",
        5, 100, 10
    )/100

    stop = st.number_input(
        "Stop Loss (%)",
        min_value=0.1,
        max_value=20.0,
        value=0.5
    )/100

    alvo = st.number_input(
        "Take Profit (%)",
        min_value=0.1,
        max_value=30.0,
        value=1.0
    )/100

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

    if st.button("Comparar estratégias"):

        if not selecionadas:
            st.warning("Selecione uma criptomoeda")

        else:
            resultados = []
            validacoes = []
            curvas = {}
            erros = []

            progresso = st.progress(0)

            for n, moeda in enumerate(selecionadas):
                try:
                    with st.spinner(
                        "Testando " + moeda
                    ):
                        df = historico(
                            moeda, tempo, dias
                        )

                        df = multitemporal(
                            df, moeda, tempo, dias
                        )

                        corte = int(len(df)*0.7)

                        treino = df.iloc[:corte].copy()
                        teste = df.iloc[corte:].copy()

                        if len(teste) < 60:
                            raise ValueError(
                                "Validação insuficiente"
                            )

                        # Rejeita séries com lacunas.
                        esperado = SEGUNDOS[tempo]

                        gaps = df["Time"].diff(
                        ).dt.total_seconds().dropna()

                        if (gaps != esperado).any():
                            raise ValueError(
                                "Histórico com lacunas"
                            )

                        candidatos = []

                        for nome in ESTRATEGIAS:
                            r, curva = backtest(
                                treino, nome,
                                capital, taxa,
                                slip, stop, alvo,
                                exposicao
                            )

                            r["Moeda"] = moeda

                            candidatos.append(r)
                            resultados.append(r)

                        elegiveis = [
                            r for r in candidatos
                            if r["Operações"] >= 10
                        ]

                        if not elegiveis:
                            erros.append(
                                moeda + ": poucas operações"
                            )
                            continue

                        melhor = max(
                            elegiveis,
                            key=lambda r: r["Retorno %"]
                        )

                        nome = melhor["Estratégia"]

                        r, curva = backtest(
                            teste, nome,
                            capital, taxa,
                            slip, stop, alvo,
                            exposicao
                        )

                        r["Moeda"] = moeda

                        r["Retorno treino %"] = (
                            melhor["Retorno %"]
                        )

                        r["Validação início"] = str(
                            teste.iloc[0]["Time"]
                        )

                        r["Validação fim"] = str(
                            teste.iloc[-1]["Time"]
                        )

                        validacoes.append(r)

                        curvas[moeda] = curva

                except Exception as e:
                    erros.append(
                        moeda + ": " + str(e)
                    )

                finally:
                    progresso.progress(
                        (n+1)/len(selecionadas)
                    )

            st.session_state.resultados_bt = resultados
            st.session_state.validacoes_bt = validacoes
            st.session_state.curvas_bt = curvas
            st.session_state.erros_bt = erros

    if "resultados_bt" in st.session_state:

        resultados = st.session_state.resultados_bt
        validacoes = st.session_state.validacoes_bt
        curvas = st.session_state.curvas_bt

        for erro in st.session_state.erros_bt:
            st.warning(erro)

        if resultados:
            tabela = pd.DataFrame(
                resultados
            ).sort_values(
                "Retorno %", ascending=False
            )

            st.subheader(
                "Ranking no período de desenvolvimento"
            )

            st.dataframe(
                tabela,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Baixar ranking CSV",
                tabela.to_csv(index=False),
                "ranking_estrategias.csv",
                "text/csv"
            )

        if validacoes:
            val = pd.DataFrame(validacoes)

            st.subheader("Validação fora da amostra")

            st.dataframe(
                val,
                hide_index=True,
                use_container_width=True
            )

            for r in validacoes:
                st.divider()

                st.write(
                    r["Moeda"]
                    + " | " + r["Estratégia"]
                )

                st.metric(
                    "Retorno na validação",
                    f'{r["Retorno %"]:.2f}%'
                )

                st.metric(
                    "Saldo final simulado",
                    f'{r["Saldo USDT"]:.2f} USDT'
                )

                st.metric(
                    "Operações",
                    r["Operações"]
                )

                if r["Operações"] < 10:
                    st.warning(
                        "Amostra pequena na validação"
                    )

                elif r["Retorno %"] <= 0:
                    st.error(
                        "Resultado não lucrativo "
                        "na validação"
                    )

                else:
                    st.info(
                        "Retorno positivo nesta amostra. "
                        "Não comprova lucro futuro."
                    )

                st.line_chart(
                    pd.Series(curvas[r["Moeda"]])
                )

            st.download_button(
                "Baixar validação CSV",
                val.to_csv(index=False),
                "validacao_estrategias.csv",
                "text/csv"
            )

        st.caption(
            "Cada moeda possui capital fictício "
            "independente. Não é uma carteira conjunta."
        )

        st.warning(
            "Não ajuste repetidamente os parâmetros "
            "usando o mesmo período de validação."
        )

elif pagina == "Histórico":

    st.subheader("📋 Histórico de alertas")

    if st.session_state.eventos:
        hist = pd.DataFrame(
            st.session_state.eventos
        )

        st.dataframe(
            hist,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Baixar histórico CSV",
            hist.to_csv(index=False),
            "historico_PL.csv",
            "text/csv"
        )

    else:
        st.info("Nenhum evento registrado")

    st.caption(
        "Histórico temporário durante a sessão."
    )
